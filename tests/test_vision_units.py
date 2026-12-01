"""Unit tests for the mono-webcam additions: camera choice, picture health, lens model, empty-table
comparison, motion watch, size sanity check, detector down-scaling, history, learned config."""
import math

import cv2
import numpy as np
import pytest

from organiser.background import TableBackground
from organiser.camera import choose_camera, frame_health
from organiser.config import forget_item, learn_home, load_config, teach_item
from organiser.geometry import rect_polygon
from organiser.history import History
from organiser.intents import (CANCEL, EMPTY_TABLE, FETCH, LEARN_HOME, NO, RETURN, TEACH, WHERE, YES, build_vocab,
                               parse, strip_wake_word)
from organiser.layout import Layout
from organiser.lens import board_points, calibrate, coverage_hint, find_chessboard, view_is_new
from organiser.motion import MotionWatch
from organiser.perception import DetectorClient, observations
from organiser.sim import SimWorld, sim_calibration

# ---------------------------------------------------------------- camera


def test_choose_camera_prefers_the_usb_webcam():
    probes = [{"index": 0, "ok": True, "width": 640, "height": 480},
              {"index": 1, "ok": True, "width": 1280, "height": 720},
              {"index": 2, "ok": False, "width": 0, "height": 0}]
    assert choose_camera(probes, "external") == 1
    assert choose_camera(probes, "builtin") == 0
    assert choose_camera(probes, "largest") == 1
    assert choose_camera([], "external") is None


def test_frame_health_verdicts():
    rng = np.random.default_rng(0)
    textured = rng.integers(60, 200, (360, 640, 3), dtype=np.uint8)
    assert frame_health(textured)["verdict"] == "ok"
    assert frame_health(np.full((360, 640, 3), 15, np.uint8))["verdict"] == "too dark"
    glare = textured.copy()
    glare[:120] = 255
    assert frame_health(glare)["verdict"] == "glare"
    flat = np.full((360, 640, 3), 128, np.uint8)
    assert frame_health(flat)["verdict"] == "blurry"


# ---------------------------------------------------------------- lens


def _synthetic_views(K, dist, size, n=12):
    obj = board_points()
    views = []
    rng = np.random.default_rng(1)
    for i in range(n):
        rvec = np.array([rng.uniform(-0.35, 0.35), rng.uniform(-0.35, 0.35), rng.uniform(-0.3, 0.3)])
        # spread the board over the whole picture (distortion shows at the edges)
        tvec = np.array([rng.uniform(-0.25, 0.10), rng.uniform(-0.15, 0.05), rng.uniform(0.45, 0.7)])
        pts, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
        pts = pts.reshape(-1, 2)
        if (pts[:, 0].min() > 5 and pts[:, 1].min() > 5 and pts[:, 0].max() < size[0] - 5
                and pts[:, 1].max() < size[1] - 5):
            views.append(pts.astype(np.float32))
    return views


def test_lens_calibration_recovers_known_distortion():
    size = (1280, 720)
    K = np.array([[900.0, 0, 640], [0, 900.0, 360], [0, 0, 1]])
    dist = np.array([-0.30, 0.10, 0.0, 0.0, 0.0])
    views = _synthetic_views(K, dist, size, 40)
    assert len(views) >= 8
    lens = calibrate(views, size)
    assert lens.rms < 0.05
    assert abs(lens.K[0, 0] - 900) < 10 and abs(lens.dist[0] - (-0.30)) < 0.03
    # a raw corner pixel maps back onto the ideal pinhole projection
    ideal = cv2.projectPoints(board_points(), np.zeros(3), np.array([-0.1, -0.05, 0.5]), lens.new_K, None)[0].reshape(-1, 2)
    raw = cv2.projectPoints(board_points(), np.zeros(3), np.array([-0.1, -0.05, 0.5]), K, dist)[0].reshape(-1, 2)
    assert np.abs(lens.undistort_points(raw) - ideal).max() < 1.0
    # half size: same lens
    half = lens.for_size((640, 360))
    assert abs(half.K[0, 0] - lens.K[0, 0] / 2) < 1e-9


def test_chessboard_found_and_views_deduplicated():
    sq, n = 40, (9, 6)
    img = np.full(((n[1] + 1) * sq + 80, (n[0] + 1) * sq + 80), 255, np.uint8)
    for r in range(n[1] + 1):
        for c in range(n[0] + 1):
            if (r + c) % 2 == 0:
                img[40 + r * sq:40 + (r + 1) * sq, 40 + c * sq:40 + (c + 1) * sq] = 0
    corners = find_chessboard(img, n)
    assert corners is not None and corners.shape == (54, 2)
    assert view_is_new(corners, [])
    assert not view_is_new(corners + 3, [corners])
    assert "top left" not in coverage_hint([corners], (img.shape[1], img.shape[0]))


# ---------------------------------------------------------------- empty table / unknown objects


@pytest.fixture
def sim_parts(cfg_dir):
    cfg = load_config(cfg_dir)
    layout = Layout(cfg)
    calib = sim_calibration(layout)
    return cfg, layout, calib, SimWorld(cfg, layout, calib)


def test_background_finds_unknown_object(sim_parts, tmp_path):
    cfg, layout, calib, sim = sim_parts
    bg = TableBackground(calib, layout, tmp_path / "bg.jpg")
    bg.learn([sim.render(include_items=False)])
    assert (tmp_path / "bg.jpg").exists()
    known = [calib.polygon_to_px(sim.polygon_xy(i), o["height"]) for i, o in enumerate(sim.objects)]
    blobs, mask = bg.blobs(sim.render(), known)
    assert len(blobs) == 1
    u = sim.unknowns[0]
    assert math.hypot(blobs[0].x - u["x"], blobs[0].y - u["y"]) < 0.02
    assert abs(blobs[0].length - u["length"]) < 0.02
    # occupancy of its footprint is high, of an empty spot zero
    box = rect_polygon(u["x"], u["y"], u["length"], u["width"], u["yaw"])
    assert bg.occupancy(box, mask) > 0.6
    assert bg.occupancy(rect_polygon(-0.1, 0.2, 0.1, 0.05, 0.0), mask) == 0.0


def test_background_ignores_global_lighting_change(sim_parts, tmp_path):
    cfg, layout, calib, sim = sim_parts
    sim.unknowns = []
    bg = TableBackground(calib, layout, tmp_path / "bg.jpg")
    empty = sim.render(include_items=False)
    bg.learn([empty])
    dimmer = cv2.convertScaleAbs(empty, alpha=0.8, beta=0)
    blobs, _mask = bg.blobs(dimmer)
    assert blobs == []


# ---------------------------------------------------------------- motion watch


class _Frames:
    def __init__(self):
        self.frame = None

    def latest(self):
        return self.frame, 0.0


def test_motion_watch_settles_and_masks_the_arm(sim_parts):
    cfg, layout, calib, sim = sim_parts
    arm = {"xy": None, "moving": False}
    watch = MotionWatch(_Frames(), calib, 0.55, settle_s=0.0, arm_xy=lambda: arm["xy"],
                        arm_moving=lambda: arm["moving"])
    still = sim.render()
    assert watch.process(still, 1.0) is None          # first frame
    assert watch.process(still, 1.1) == 0.0
    assert watch.last_motion == 0.0
    # a hand appears in the zone while the arm stands still -> motion
    sim.hand = (0.25, 0.10)
    assert watch.process(sim.render(), 1.2) > watch.min_fraction
    assert watch.last_motion == 1.2
    # the arm moves (its own pixels are masked): no intrusion
    sim.hand = None
    watch.process(sim.render(), 1.3)
    arm["moving"] = True
    arm["xy"] = (0.30, 0.0)
    before = watch.last_intrusion
    frame_a = sim.render()
    cv2.circle(frame_a, tuple(map(int, calib.xy_to_pixel(0.30, 0.0, 0.12))), 30, (0, 0, 0), -1)   # the gripper
    watch.process(frame_a, 1.4)
    assert watch.last_intrusion == before
    # ... but a hand far from the arm during the move is an intrusion
    sim.hand = (0.10, -0.35)
    watch.process(sim.render(), 1.5)
    assert watch.last_intrusion == 1.5


# ---------------------------------------------------------------- detections


def test_size_check_drops_implausible_detections(sim_parts):
    cfg, layout, calib, sim = sim_parts
    good = calib.polygon_to_px(rect_polygon(0.3, 0.0, 0.20, 0.03, 0.0), 0.028)
    tiny = calib.polygon_to_px(rect_polygon(0.2, 0.2, 0.03, 0.01, 0.0), 0.028)
    huge = calib.polygon_to_px(rect_polygon(0.0, -0.2, 0.60, 0.30, 0.0), 0.028)
    dets = [{"cls": "screwdriver", "conf": 0.9, "polygon": good}, {"cls": "screwdriver", "conf": 0.8, "polygon": tiny},
            {"cls": "screwdriver", "conf": 0.7, "polygon": huge}]
    rejected = []
    items, _safety = observations(dets, cfg, calib, 0.5, rejected)
    assert len(items) == 1 and abs(items[0].x - 0.3) < 0.01
    assert len(rejected) == 2


def test_detector_client_downscales_and_scales_back(monkeypatch):
    sent = {}

    class Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"ms": 12.0, "detections": [{"cls": "pliers", "conf": 0.9, "box": [100, 50, 200, 100],
                                                "polygon": [[100, 50], [200, 50], [200, 100]]}]}

    def fake_post(url, files, data, timeout):
        img = cv2.imdecode(np.frombuffer(files["image"][1], np.uint8), cv2.IMREAD_COLOR)
        sent["shape"] = img.shape
        return Resp()

    monkeypatch.setattr("organiser.perception.requests.post", fake_post)
    client = DetectorClient("http://gpu:8765", send_width=960)
    dets = client.detect(np.zeros((1080, 1920, 3), np.uint8), ["pliers"])
    assert sent["shape"][1] == 960
    assert dets[0]["polygon"][1] == [400.0, 100.0]
    assert dets[0]["box"] == [200.0, 100.0, 400.0, 200.0]
    assert client.ok and client.round_trip_ms is not None


# ---------------------------------------------------------------- language


def test_multi_item_and_new_intents(cfg_dir):
    vocab = build_vocab(load_config(cfg_dir))
    i = parse("give me the pliers, the cutter and the tape", vocab)
    assert (i.kind, i.items) == (FETCH, ["pliers", "wire_cutter", "tape_measure"])
    i = parse("put the scissors and the screwdriver back", vocab)
    assert (i.kind, i.items) == (RETURN, ["scissors", "screwdriver"])
    i = parse("bring me the plyers", vocab)
    assert i.kind == FETCH and i.items == [] and i.candidate == "pliers"
    assert parse("where are the pliers and the scissors", vocab).items == ["pliers", "scissors"]
    assert parse("where are the pliers and the scissors", vocab).kind == WHERE
    assert parse("this is where the pliers live", vocab).kind == LEARN_HOME
    assert (parse("this is a hex key", vocab).kind, parse("this is a hex key", vocab).name) == (TEACH, "hex key")
    assert parse("this is a screwdriver", vocab).kind == LEARN_HOME
    assert parse("the table is empty", vocab).kind == EMPTY_TABLE
    assert parse("never mind", vocab).kind == CANCEL
    assert parse("yes please", vocab).kind == YES
    assert (parse("no, the wire cutter", vocab).kind, parse("no, the wire cutter", vocab).items) == (NO, ["wire_cutter"])


def test_wake_word_after_a_filler_word():
    assert strip_wake_word("okay piper give me the pliers", ["piper"]) == (True, "give me the pliers")
    assert strip_wake_word("so I think piper should", ["piper"])[0] is False


# ---------------------------------------------------------------- history and learned config


def test_history_stats(tmp_path):
    h = History(tmp_path)
    h.task_started("fetch", "pliers")
    h.task_finished("fetch", "pliers", "ok")
    h.task_started("fetch", "pliers")
    h.task_finished("fetch", "pliers", "ok")
    h.task_started("return", "scissors")
    h.task_finished("return", "scissors", "refused", "no room")
    h.snapshot(np.zeros((10, 10, 3), np.uint8), "test")
    s = h.stats()
    assert (s["tasks_ok"], s["tasks_failed"]) == (2, 1)
    assert s["top_items"] == [("pliers", 2)]
    assert s["snapshots"] == 1
    assert len(History(tmp_path).records) == len(h.records)       # reloaded from the jsonl file


def test_learned_overlay(cfg_dir):
    cfg = load_config(cfg_dir)
    assert not cfg.changed()
    home = learn_home(cfg, "pliers", 0.2, 0.3, 45.0)
    assert cfg.changed()
    cfg2 = load_config(cfg_dir)
    assert cfg2.layout["homes"][home] == {"x": 0.2, "y": 0.3, "yaw_deg": 45.0}
    assert cfg2.items["pliers"].home == home
    name = teach_item(cfg2, "Hex Key", 0.07, 0.012, 0.25, -0.1, 30.0)
    cfg3 = load_config(cfg_dir)
    assert name == "hex_key" and cfg3.items["hex_key"].learned and cfg3.items["hex_key"].prompt == "hex key"
    assert "hex key" in cfg3.prompts()
    with pytest.raises(ValueError):
        teach_item(cfg3, "pliers", 0.1, 0.02, 0, 0, 0)
    assert forget_item(cfg3, "hex_key")
    assert "hex_key" not in load_config(cfg_dir).items
    # the hand-written files are untouched
    assert "learned" not in (cfg_dir / "items.yaml").read_text(encoding="utf-8")
