"""Detections -> items on the table (arm frame), tracked over a few frames.

Also keeps track of "unknown" objects: things the empty-table comparison (background.py) sees
that the detector did not name. They are shown on the web page, kept clear of when placing, and
can be taught a name.
"""
import json
import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np
import requests

from .calib import detect_markers
from .geometry import point_in_polygon, polygon_centroid, wrap_half_pi

SAFETY_HEIGHT_M = 0.05  # hands/arms hover a few cm above the table


class DetectorClient:
    """Talks to gpu_server/server.py on the GPU machine.

    Frames wider than send_width are shrunk before upload (a 1080p JPEG is ~4x the bytes of a
    720p one and the detector does not need more); the outlines come back scaled to full size.
    """

    def __init__(self, base_url, timeout=5.0, send_width=1280):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.send_width = int(send_width) if send_width else 0
        self.ok = False
        self.last_error = "not contacted yet"
        self.last_ms = None          # model time on the GPU machine
        self.round_trip_ms = None    # including the network and JPEG coding
        self.models = {}

    def check(self):
        """Ask the server what it has loaded (does not raise)."""
        try:
            resp = requests.get(f"{self.base_url}/health", timeout=self.timeout)
            resp.raise_for_status()
            self.models = resp.json()
            self.ok = True
            self.last_error = ""
        except Exception as exc:
            self.ok = False
            self.last_error = f"{type(exc).__name__}: {exc}"
        return self.ok

    def detect(self, frame, prompts, conf=0.25):
        scale = 1.0
        if self.send_width and frame.shape[1] > self.send_width:
            scale = frame.shape[1] / self.send_width
            frame = cv2.resize(frame, (self.send_width, int(round(frame.shape[0] / scale))), interpolation=cv2.INTER_AREA)
        start = time.perf_counter()
        ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            raise RuntimeError("could not encode frame")
        try:
            resp = requests.post(
                f"{self.base_url}/detect",
                files={"image": ("frame.jpg", jpg.tobytes(), "image/jpeg")},
                data={"classes": json.dumps(prompts), "conf": str(conf)},
                timeout=self.timeout,
            )
            resp.raise_for_status()
            body = resp.json()
        except Exception as exc:
            self.ok = False
            self.last_error = f"{type(exc).__name__}: {exc}"
            raise
        self.ok = True
        self.last_error = ""
        self.last_ms = body.get("ms")
        self.round_trip_ms = round(1000 * (time.perf_counter() - start), 1)
        dets = body["detections"]
        if scale != 1.0:
            for det in dets:
                det["polygon"] = [[u * scale, v * scale] for u, v in det["polygon"]]
                if "box" in det:
                    det["box"] = [c * scale for c in det["box"]]
        return dets


@dataclass
class Observation:
    kind: str                 # item name (items.yaml) or a safety class ("hand", "person")
    conf: float
    polygon_px: list
    polygon_xy: list
    x: float
    y: float
    axis: float               # long-axis direction (rad, in [-pi/2, pi/2))
    length: float
    width: float


def make_observation(det, kind, height, calib):
    polygon_xy = calib.polygon_to_xy(det["polygon"], height)
    x, y = polygon_centroid(polygon_xy)
    (_cx, _cy), (w, h), angle = cv2.minAreaRect(np.asarray(polygon_xy, dtype=np.float32))
    # minAreaRect's angle belongs to the "w" side
    axis = math.radians(angle) if w >= h else math.radians(angle) + math.pi / 2.0
    return Observation(kind, float(det["conf"]), det["polygon"], polygon_xy, x, y,
                       wrap_half_pi(axis), float(max(w, h)), float(min(w, h)))


def size_plausible(obs, spec, low=0.35, high=2.5):
    """A detection whose outline is far smaller or larger than the item's size in items.yaml is almost
    certainly something else (a pen called "screwdriver", a whole tray called "pliers")."""
    if not low and not high:
        return True
    return low * spec.length <= obs.length <= high * spec.length


def observations(detections, cfg, calib, table_half=0.5, rejected=None):
    """Split raw detections into item observations and safety observations (hands, people).
    rejected: optional list that collects (kind, reason) for detections thrown away."""
    p = cfg.section("perception")
    low, high = p.get("size_check", [0.35, 2.5]) or (0, 0)
    items, safety = [], []
    for det in detections:
        spec = cfg.item_for_prompt(det["cls"])
        if spec is not None:
            obs = make_observation(det, spec.name, spec.height, calib)
            if not (abs(obs.x) <= table_half + 0.03 and abs(obs.y) <= table_half + 0.03):
                continue
            if not size_plausible(obs, spec, low, high):
                if rejected is not None:
                    rejected.append((spec.name, f"{1000 * obs.length:.0f} mm long, expected about "
                                                f"{1000 * spec.length:.0f} mm"))
                continue
            items.append(obs)
        elif det["cls"] in cfg.safety_classes:
            safety.append(make_observation(det, det["cls"], SAFETY_HEIGHT_M, calib))
    # The open-vocabulary detector sometimes names one object twice (pliers / wire cutter):
    # keep only the most confident label per spot.
    items.sort(key=lambda o: -o.conf)
    kept = []
    for obs in items:
        if all(math.hypot(obs.x - k.x, obs.y - k.y) > 0.03 for k in kept):
            kept.append(obs)
    return kept, safety


@dataclass
class TrackedItem:
    uid: str                  # "pliers", or "pliers #2" for a second one
    kind: str
    obs: Observation
    hits: deque = field(default_factory=lambda: deque(maxlen=3))
    misses: int = 0
    state: str = ""
    state_since: float = 0.0  # when the item got its current state (for "left on the pad for 10 min")
    reachable: bool = True
    last_seen: float = 0.0

    @property
    def x(self):
        return self.obs.x

    @property
    def y(self):
        return self.obs.y


class WorldModel:
    """Items confirmed over several frames. Only updated while the arm is out of the way."""

    def __init__(self, confirm_frames=2, forget_frames=4, match_radius=0.05):
        self.confirm_frames = confirm_frames
        self.forget_frames = forget_frames
        self.match_radius = match_radius
        self.tracks = []
        self.lock = threading.RLock()

    def clear(self):
        with self.lock:
            self.tracks = []

    def update(self, item_obs):
        with self.lock:
            unmatched = list(self.tracks)
            for obs in item_obs:
                best = min(
                    (t for t in unmatched if t.kind == obs.kind),
                    key=lambda t: math.hypot(t.x - obs.x, t.y - obs.y),
                    default=None,
                )
                if best is not None and math.hypot(best.x - obs.x, best.y - obs.y) <= self.match_radius:
                    unmatched.remove(best)
                    best.obs = obs
                    best.hits.append(True)
                    best.misses = 0
                    best.last_seen = time.time()
                else:
                    track = TrackedItem(self._new_uid(obs.kind), obs.kind, obs, last_seen=time.time())
                    track.hits.append(True)
                    self.tracks.append(track)
            for track in unmatched:
                track.hits.append(False)
                track.misses += 1
            self.tracks = [t for t in self.tracks if t.misses < self.forget_frames]

    def forget_kinds(self, keep_kinds):
        """Drop tracks of items that are no longer in the configuration."""
        with self.lock:
            self.tracks = [t for t in self.tracks if t.kind in keep_kinds]

    def _new_uid(self, kind):
        used = {t.uid for t in self.tracks}
        if kind not in used:
            return kind
        n = 2
        while f"{kind} #{n}" in used:
            n += 1
        return f"{kind} #{n}"

    def confirmed(self):
        with self.lock:
            return [t for t in self.tracks if sum(t.hits) >= self.confirm_frames]

    def of_kind(self, kind):
        return [t for t in self.confirmed() if t.kind == kind]


class UnknownTracker:
    """Unknown blobs seen in consecutive frames at about the same place."""

    def __init__(self, confirm=2, forget=3, radius=0.05):
        self.confirm = confirm
        self.forget = forget
        self.radius = radius
        self.tracks = []        # dicts: blob, hits, misses, uid

    def update(self, blobs):
        unmatched = list(self.tracks)
        for blob in blobs:
            best = min(unmatched, key=lambda t: math.hypot(t["blob"].x - blob.x, t["blob"].y - blob.y), default=None)
            if best is not None and math.hypot(best["blob"].x - blob.x, best["blob"].y - blob.y) <= self.radius:
                unmatched.remove(best)
                best["blob"] = blob
                best["hits"] = min(best["hits"] + 1, 10)
                best["misses"] = 0
            else:
                self.tracks.append({"blob": blob, "hits": 1, "misses": 0, "uid": self._uid()})
        for t in unmatched:
            t["misses"] += 1
        self.tracks = [t for t in self.tracks if t["misses"] < self.forget]

    def _uid(self):
        used = {t["uid"] for t in self.tracks}
        n = 1
        while f"unknown {n}" in used:
            n += 1
        return f"unknown {n}"

    def confirmed(self):
        return [t for t in self.tracks if t["hits"] >= self.confirm]

    def clear(self):
        self.tracks = []


class Perception:
    """Runs detection on the newest camera frame and keeps the world model current."""

    def __init__(self, cfg, camera, detector, calib, world, background=None):
        self.cfg = cfg
        self.camera = camera
        self.detector = detector
        self.calib = calib
        self.world = world
        self.background = background
        p = cfg.section("perception")
        self.conf = float(p.get("conf", 0.25))
        self.bump_px = float(p.get("marker_bump_px", 8))
        self.hand_zone = float(p.get("hand_zone_radius_m", 0.55))
        self.lock = threading.Lock()
        self.last_safety = []
        self.last_items = []
        self.last_unknown = []
        self.last_rejected = []
        self.last_fg_mask = None
        self.unknown = UnknownTracker()
        self.markers_ok = ("hidden", "not checked yet")
        self.last_frame = None
        self.last_frame_stamp = 0.0     # capture time of the frame the last detection ran on
        self.last_update = 0.0
        self.arm_outline = None         # set by the app: callable -> arm outline in pixels (masked from blobs) or None

    def detect_once(self):
        frame, stamp = self.camera.latest()
        if frame is None:
            raise RuntimeError("no camera frame")
        self.last_frame_stamp = stamp
        dets = self.detector.detect(frame, self.cfg.prompts(), self.conf)
        half = float(self.cfg.layout.get("table", {}).get("half_size_m", 0.5))
        rejected = []
        items, safety = observations(dets, self.cfg, self.calib, half, rejected)
        self.last_rejected = rejected
        markers = detect_markers(frame)
        return frame, items, safety, markers

    def step(self, update_world=True):
        """One detection cycle. Returns (items, safety)."""
        with self.lock:
            frame, items, safety, markers = self.detect_once()
            self.last_frame = frame
            self.last_items = items
            self.last_safety = safety
            self.markers_ok = self.calib.check_markers(markers, self.bump_px)
            if update_world:
                self.world.update(items)
                self._update_unknown(frame, items, safety)   # only with the arm parked, like the world model
            self.last_update = time.time()
            return items, safety

    def _update_unknown(self, frame, items, safety):
        if self.background is None or not self.background.ready:
            self.last_unknown = []
            self.last_fg_mask = None
            return
        exclude = [o.polygon_px for o in items] + [o.polygon_px for o in safety]
        arm = self.arm_outline() if callable(self.arm_outline) else None
        if arm:
            exclude.append(arm)
        try:
            blobs, mask = self.background.blobs(frame, exclude)
        except Exception as exc:
            self.background.status = f"error: {exc}"
            return
        # a blob overlapping a known item is that item's shadow / a mis-sized outline, not a new thing
        known = [t.obs.polygon_xy for t in self.world.confirmed()]
        blobs = [b for b in blobs
                 if not any(point_in_polygon(b.x, b.y, poly) for poly in known)
                 and not any(point_in_polygon(px, py, b.polygon_xy) for poly in known for px, py in poly[::3])]
        self.last_unknown = blobs
        self.last_fg_mask = mask
        self.unknown.update(blobs)

    def confirmed_unknown(self):
        return [t["blob"] for t in self.unknown.confirmed()]

    def occupied(self, polygon_xy, height=0.0):
        """Share of a footprint covered by anything on the table (0 when no empty-table picture exists)."""
        if self.background is None or not self.background.ready or self.last_fg_mask is None:
            return 0.0
        return self.background.occupancy(polygon_xy, self.last_fg_mask, height)

    def refresh(self, frames=2):
        """Forget everything and look again (after the arm has moved things)."""
        self.world.clear()
        self.unknown.clear()
        for _ in range(frames):
            self.step()

    def intrusions(self, safety_obs=None, arm_xy=None):
        """Safety detections inside the arm's zone (ignoring ones on the arm itself)."""
        found = []
        for obs in self.last_safety if safety_obs is None else safety_obs:
            for px, py in obs.polygon_xy:
                if math.hypot(px, py) > self.hand_zone:
                    continue
                if arm_xy is not None and _near_segment(px, py, (0.0, 0.0), arm_xy, 0.10):
                    continue  # the arm itself, misread as a hand
                found.append(obs)
                break
        return found


def _near_segment(px, py, a, b, radius):
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    length2 = dx * dx + dy * dy
    t = 0.0 if length2 == 0 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / length2))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy)) <= radius
