"""A pretend table for running everything without camera, GPU server or arm (python -m organiser.app --sim).

Draws a top view of the table with the calibration markers and the items, answers like the
detector would (outline polygons in pixels), and lets FakeArm pick items up and put them down.
"""
import math
import random
import time

import cv2
import numpy as np

from .calib import ARUCO_DICT_ID, Calibration
from .geometry import point_in_polygon, rect_polygon
from .grasp import width_across

COLOURS = [(60, 60, 200), (40, 160, 40), (200, 120, 40), (160, 60, 160), (40, 180, 200), (90, 90, 90),
           (30, 90, 150), (20, 20, 160)]
MARKER_SIZE_M = 0.05


class SimWorld:
    def __init__(self, cfg, layout, calib, seed=3, with_unknown=True):
        self.cfg = cfg
        self.layout = layout
        self.calib = calib
        self.objects = []
        self.unknowns = []        # things on the table the detector does NOT know (for the empty-table comparison)
        self.with_unknown = with_unknown
        self.held = None          # index into objects
        self.held_rel = 0.0       # item axis relative to the closing direction while held
        self.hand = None          # (x, y) of a pretend hand, or None
        self.arm_state = None     # callable -> (x, y, closing) of the gripper, set by the app
        self.rng = random.Random(seed)
        self.dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICT_ID)
        self.scatter()

    # ------------------------------------------------------------- setup

    def scatter(self):
        """Put every item somewhere plausible: pickable ones loose in reach, the others where they live."""
        self.objects, self.held = [], None
        lay = self.layout
        # one thing nobody told the detector about: a small box near the person, on their left, within reach
        self.unknowns = []
        if self.with_unknown:
            self.unknowns.append({"x": 0.22, "y": -0.32, "yaw": 0.4, "length": 0.09, "width": 0.05, "height": 0.03,
                                  "colour": (80, 40, 120)})
        placed = [rect_polygon(u["x"], u["y"], u["length"] + 0.03, u["width"] + 0.03, u["yaw"]) for u in self.unknowns]
        for i, (name, spec) in enumerate(self.cfg.items.items()):
            colour = COLOURS[i % len(COLOURS)]
            if spec.hot and lay.soldering_stand:
                x, y, _r = lay.soldering_stand
                yaw = math.radians(45)
            elif spec.no_pick:
                x, y, yaw = 0.33, 0.40, 0.3          # front-right corner, out of reach
            else:
                for _ in range(2000):
                    r = self.rng.uniform(0.2, 0.40)
                    a = math.radians(self.rng.uniform(-135, 135))
                    x, y = r * math.cos(a), r * math.sin(a)
                    yaw = self.rng.uniform(-math.pi / 2, math.pi / 2)
                    poly = rect_polygon(x, y, spec.length + 0.03, spec.width + 0.03, yaw)
                    keep_off = [(lay.pad[0], lay.pad[1], lay.pad_radius + 0.07)] + \
                               [(hx, hy, 0.06) for hx, hy, _ in lay.homes.values()] + \
                               [(mx, my, 0.05) for mx, my in lay.markers.values()]
                    if any(math.hypot(px - kx, py - ky) < kr for px, py in poly for kx, ky, kr in keep_off):
                        continue
                    if any(lay.tray_at(px, py) or not lay.on_table(px, py) for px, py in poly):
                        continue
                    if any(point_in_polygon(px, py, other) or point_in_polygon(ox, oy, poly)
                           for other in placed for px, py in poly for ox, oy in other):
                        continue
                    break
            placed.append(rect_polygon(x, y, spec.length, spec.width, yaw))
            self.objects.append({"kind": name, "prompt": spec.prompt, "x": x, "y": y, "yaw": yaw,
                                 "length": spec.length, "width": spec.width, "height": spec.height,
                                 "colour": colour})

    def marker_pixels(self):
        return {mid: self.calib.xy_to_pixel(x, y) for mid, (x, y) in self.layout.markers.items()}

    # ------------------------------------------------------------- object geometry

    def _pose(self, i):
        o = self.objects[i]
        if i == self.held and self.arm_state is not None:
            x, y, closing = self.arm_state()
            return x, y, closing + self.held_rel, o["height"] + 0.03
        return o["x"], o["y"], o["yaw"], o["height"]

    def polygon_xy(self, i):
        x, y, yaw, _h = self._pose(i)
        o = self.objects[i]
        return rect_polygon(x, y, o["length"], o["width"], yaw)

    # ------------------------------------------------------------- arm interaction

    def grip(self, x, y, z_above_table, closing, open_width):
        """Fingers close at (x, y). Returns the width they stop at (0 = nothing between them)."""
        for i, o in enumerate(self.objects):
            if i == self.held or not point_in_polygon(x, y, self.polygon_xy(i)):
                continue
            if z_above_table > o["height"] + 0.005:
                continue
            width = width_across(self.polygon_xy(i), x, y, closing - math.pi / 2, 0.0)
            if 0.0 < width <= open_width:
                self.held = i
                self.held_rel = o["yaw"] - closing
                return width
        return 0.0

    def release(self, x, y, closing):
        if self.held is None:
            return
        o = self.objects[self.held]
        o["x"], o["y"], o["yaw"] = x, y, closing + self.held_rel
        self.held = None

    # ------------------------------------------------------------- what the camera / detector see

    def detections(self, prompts):
        dets = []
        for i, o in enumerate(self.objects):
            if o["prompt"] not in prompts or o.get("taken"):
                continue
            _x, _y, _yaw, height = self._pose(i)
            poly = self.calib.polygon_to_px(self.polygon_xy(i), height)
            xs, ys = [p[0] for p in poly], [p[1] for p in poly]
            dets.append({"cls": o["prompt"], "conf": 0.9, "box": [min(xs), min(ys), max(xs), max(ys)], "polygon": poly})
        if self.hand is not None and "hand" in prompts:
            poly = self.calib.polygon_to_px(rect_polygon(self.hand[0], self.hand[1], 0.18, 0.09, 0.0), 0.05)
            xs, ys = [p[0] for p in poly], [p[1] for p in poly]
            dets.append({"cls": "hand", "conf": 0.8, "box": [min(xs), min(ys), max(xs), max(ys)], "polygon": poly})
        return dets

    def adopt_learned(self):
        """After teaching: an unknown thing lying at a taught item's home becomes that item (the pretend
        detector now 'knows' it, as the real open-vocabulary detector would from its new text prompt)."""
        adopted = []
        known = {o["kind"] for o in self.objects}
        homes = (self.cfg.layout.get("homes") or {})
        for name, spec in self.cfg.items.items():
            if not spec.learned or name in known:
                continue
            if spec.seen_at:
                hx, hy = spec.seen_at
            elif spec.home in homes:
                hx, hy = float(homes[spec.home]["x"]), float(homes[spec.home]["y"])
            else:
                continue
            near = [u for u in self.unknowns if math.hypot(u["x"] - hx, u["y"] - hy) < 0.06]
            if not near:
                continue
            u = near[0]
            self.unknowns.remove(u)
            self.objects.append({"kind": name, "prompt": spec.prompt, "x": u["x"], "y": u["y"], "yaw": u["yaw"],
                                 "length": u["length"], "width": u["width"], "height": u["height"],
                                 "colour": u["colour"]})
            adopted.append(name)
        return adopted

    # ------------------------------------------------------------- the person at the table

    def take_from_pad(self):
        """The person picks up whatever lies on the handover pad (it leaves the table). Returns their kinds."""
        taken = []
        for i, o in enumerate(self.objects):
            if i != self.held and self.layout.on_pad(o["x"], o["y"]) and not o.get("taken"):
                o["taken"] = True
                o["x"], o["y"] = 0.80, 0.0          # off the table, in the person's hand
                taken.append(o["kind"])
        return taken

    def put_down_taken(self):
        """The person lays everything they took back on the table, loose, near the front."""
        spots = [(0.27, -0.10, 0.3), (0.22, 0.08, -0.4), (0.30, 0.12, 1.2), (0.20, -0.02, 0.9)]
        back = []
        for o in self.objects:
            if o.get("taken"):
                x, y, yaw = spots[len(back) % len(spots)]
                o["x"], o["y"], o["yaw"] = x, y, yaw
                o.pop("taken")
                back.append(o["kind"])
        return back

    def _static_layer(self):
        """The table, tape marks, markers and arm base: drawn once (warping the markers is slow)."""
        key = (id(self.layout), self.calib.image_size)
        if getattr(self, "_static_key", None) != key:
            self._static = self._draw_static()
            self._static_key = key
        return self._static

    def render(self, include_items=True):
        """Top view as the camera would see it. include_items=False draws the EMPTY table (for learning it)."""
        img = self._static_layer().copy()
        scale = abs(self.calib.xy_to_pixel(0.1, 0)[1] - self.calib.xy_to_pixel(0, 0)[1]) / 0.1
        base = self.calib.xy_to_pixel(0.0, 0.0)
        return self._draw_dynamic(img, scale, base, include_items)

    def _draw_static(self):
        w, h = self.calib.image_size
        img = np.full((h, w, 3), (55, 55, 55), np.uint8)
        half = self.layout.half
        table = self.calib.polygon_to_px([[half, half], [half, -half], [-half, -half], [-half, half]])
        cv2.fillPoly(img, [np.int32(table)], (176, 196, 210))
        # tape marks on the table
        px = self.calib.xy_to_pixel(self.layout.pad[0], self.layout.pad[1])
        scale = abs(self.calib.xy_to_pixel(0.1, 0)[1] - self.calib.xy_to_pixel(0, 0)[1]) / 0.1
        cv2.circle(img, tuple(map(int, px)), int(self.layout.pad_radius * scale), (120, 160, 120), 3)
        for tray in self.layout.trays.values():
            cv2.polylines(img, [np.int32(self.calib.polygon_to_px(tray["corners"]))], True, (130, 130, 130), 3)
        for mid, (mx, my) in self.layout.markers.items():
            s = MARKER_SIZE_M / 2
            dst = np.float32(self.calib.polygon_to_px([[mx + s, my + s], [mx + s, my - s], [mx - s, my - s], [mx - s, my + s]]))
            tile = cv2.aruco.generateImageMarker(self.dictionary, mid, 120)
            tile = cv2.copyMakeBorder(tile, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
            n = tile.shape[0]
            M = cv2.getPerspectiveTransform(np.float32([[0, 0], [n, 0], [n, n], [0, n]]), dst)
            warped = cv2.warpPerspective(cv2.cvtColor(tile, cv2.COLOR_GRAY2BGR), M, (w, h))
            mask = cv2.warpPerspective(np.full((n, n), 255, np.uint8), M, (w, h))
            img[mask > 0] = warped[mask > 0]
        # arm base
        base = self.calib.xy_to_pixel(0.0, 0.0)
        cv2.circle(img, tuple(map(int, base)), int(0.07 * scale), (40, 40, 40), -1)
        return img

    def _draw_dynamic(self, img, scale, base, include_items=True):
        # unknown things first (items may lie on top of them)
        for u in (self.unknowns if include_items else []):
            poly = np.int32(self.calib.polygon_to_px(rect_polygon(u["x"], u["y"], u["length"], u["width"], u["yaw"]),
                                                     u["height"]))
            cv2.fillPoly(img, [poly], u["colour"])
            cv2.polylines(img, [poly], True, (20, 20, 20), 2)
        # items (held one last, on top)
        order = [i for i in range(len(self.objects)) if i != self.held] + ([self.held] if self.held is not None else [])
        for i in (order if include_items else []):
            o = self.objects[i]
            if o.get("taken"):
                continue
            _x, _y, _yaw, height = self._pose(i)
            poly = np.int32(self.calib.polygon_to_px(self.polygon_xy(i), height))
            cv2.fillPoly(img, [poly], o["colour"])
            cv2.polylines(img, [poly], True, (20, 20, 20), 2)
        # arm link and gripper
        if self.arm_state is not None:
            x, y, closing = self.arm_state()
            tip = self.calib.xy_to_pixel(x, y, 0.15)
            cv2.line(img, tuple(map(int, base)), tuple(map(int, tip)), (70, 70, 70), int(0.045 * scale))
            dx, dy = 0.035 * math.cos(closing), 0.035 * math.sin(closing)
            a = self.calib.xy_to_pixel(x + dx, y + dy, 0.15)
            b = self.calib.xy_to_pixel(x - dx, y - dy, 0.15)
            cv2.line(img, tuple(map(int, a)), tuple(map(int, b)), (30, 30, 30), int(0.02 * scale))
        if self.hand is not None and include_items:
            poly = np.int32(self.calib.polygon_to_px(rect_polygon(self.hand[0], self.hand[1], 0.18, 0.09, 0.0), 0.05))
            cv2.fillPoly(img, [poly], (140, 170, 225))
        return img


class SimCamera:
    index = "sim"
    backend = "sim"
    lens = None

    def __init__(self, sim):
        self.sim = sim
        self.size = sim.calib.image_size

    def latest(self):
        return self.sim.render(), time.time()

    def empty_frame(self):
        """The empty table (a real camera has no such thing: the person clears the table first)."""
        return self.sim.render(include_items=False)

    def health(self):
        return {"verdict": "ok", "brightness": 150.0, "clipped": 0.0, "dark": 0.0, "sharpness": 500.0,
                "fps": 4.0, "age_s": 0.0}

    def wait_first_frame(self, timeout=5.0):
        pass

    def close(self):
        pass


class SimDetector:
    ok = True
    last_error = ""
    last_ms = 1.0

    def __init__(self, sim):
        self.sim = sim

    def detect(self, frame, prompts, conf=0.25):
        return self.sim.detections(prompts)


def sim_calibration(layout, camera_height=1.3):
    calib = Calibration.synthetic(camera_height_m=camera_height)
    calib.marker_px = {mid: calib.xy_to_pixel(x, y) for mid, (x, y) in layout.markers.items()}
    return calib
