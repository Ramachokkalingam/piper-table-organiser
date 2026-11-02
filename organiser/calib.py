"""Camera <-> arm calibration: overhead pixels to table coordinates in the arm's base frame.

The table is flat, so a homography maps image pixels of things lying ON the table to (x, y) in
metres. It is fitted from ArUco markers taped to the table whose arm-frame positions are known
(touched with the gripper tip, or measured with a tape for a first rough calibration).

Parallax: the top of an object of height h is closer to the camera, so it appears pushed away
from the point straight under the camera (the nadir). Corrected with
    xy_true = nadir + (xy_seen - nadir) * (H - h) / H        (H = camera height above the table)
"""
import math
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

ARUCO_DICT_ID = cv2.aruco.DICT_4X4_50


def _aruco_detector():
    dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICT_ID)
    return cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())


_DETECTOR = None


def detect_markers(frame):
    """{marker_id: (u, v)} pixel centre of every ArUco marker in the frame."""
    global _DETECTOR
    if _DETECTOR is None:
        _DETECTOR = _aruco_detector()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    corners, ids, _rejected = _DETECTOR.detectMarkers(gray)
    found = {}
    if ids is not None:
        for marker_id, quad in zip(ids.flatten(), corners):
            cx, cy = quad[0].mean(axis=0)
            found[int(marker_id)] = (float(cx), float(cy))
    return found


def average_markers(camera, frames=10, period=0.1):
    """Average marker centres over several frames (camera.latest() -> (frame, t))."""
    sums, counts = {}, {}
    for _ in range(frames):
        frame, _t = camera.latest()
        if frame is not None:
            for mid, (u, v) in detect_markers(frame).items():
                su, sv = sums.get(mid, (0.0, 0.0))
                sums[mid] = (su + u, sv + v)
                counts[mid] = counts.get(mid, 0) + 1
        time.sleep(period)
    return {mid: (sums[mid][0] / counts[mid], sums[mid][1] / counts[mid]) for mid in sums}


class Calibration:
    def __init__(self, H, image_size, camera_height_m, marker_px=None, table_z=0.0,
                 source="measured", fit_errors_mm=None, down_rpy=None, undistorted=None):
        self.undistorted = undistorted   # True/False: made with/without lens.yaml correction; None = unknown (old file)
        self.H = np.asarray(H, dtype=float)
        self.H_inv = np.linalg.inv(self.H)
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.camera_height = float(camera_height_m)
        self.marker_px = {int(k): tuple(map(float, v)) for k, v in (marker_px or {}).items()}
        self.table_z = float(table_z)
        self.source = source
        self.fit_errors_mm = fit_errors_mm or {}
        self.down_rpy = down_rpy
        w, h = self.image_size
        self.nadir = self._apply(self.H, w / 2.0, h / 2.0)  # camera looks straight down

    # ------------------------------------------------------------- mapping

    @staticmethod
    def _apply(M, a, b):
        p = M @ np.array([a, b, 1.0])
        return float(p[0] / p[2]), float(p[1] / p[2])

    def pixel_to_xy(self, u, v, height=0.0):
        x, y = self._apply(self.H, u, v)
        if height:
            k = (self.camera_height - height) / self.camera_height
            x = self.nadir[0] + (x - self.nadir[0]) * k
            y = self.nadir[1] + (y - self.nadir[1]) * k
        return x, y

    def xy_to_pixel(self, x, y, height=0.0):
        if height:
            k = self.camera_height / (self.camera_height - height)
            x = self.nadir[0] + (x - self.nadir[0]) * k
            y = self.nadir[1] + (y - self.nadir[1]) * k
        return self._apply(self.H_inv, x, y)

    def polygon_to_xy(self, polygon_px, height=0.0):
        return [list(self.pixel_to_xy(u, v, height)) for u, v in polygon_px]

    def polygon_to_px(self, polygon_xy, height=0.0):
        return [list(self.xy_to_pixel(x, y, height)) for x, y in polygon_xy]

    # ------------------------------------------------------------- camera bump

    def check_markers(self, seen, max_shift_px=8.0, min_visible=2):
        """(status, message), status one of "ok", "moved", "hidden".

        "moved": a marker is not where it was at calibration -> the camera (or the marker) moved.
        "hidden": too few markers visible to tell (covered by objects, hands or the arm).
        """
        if not self.marker_px:
            return "ok", "no reference markers stored"
        visible = [mid for mid in self.marker_px if mid in seen]
        moved = [mid for mid in visible if math.dist(seen[mid], self.marker_px[mid]) > max_shift_px]
        if moved:
            return "moved", f"camera moved (marker {', '.join(map(str, moved))} shifted); recalibrate"
        if len(visible) < min_visible:
            return "hidden", f"only {len(visible)} calibration marker(s) visible; uncover them"
        return "ok", "ok"

    # ------------------------------------------------------------- fitting / io

    @classmethod
    def fit(cls, marker_px, marker_xy, image_size, camera_height_m, **kwargs):
        """Least-squares homography from >= 4 markers seen at marker_px and located at marker_xy."""
        ids = sorted(set(marker_px) & set(marker_xy))
        if len(ids) < 4:
            raise ValueError(f"need 4 markers both seen and located, have {ids}")
        src = np.array([marker_px[i] for i in ids], dtype=np.float64)
        dst = np.array([marker_xy[i] for i in ids], dtype=np.float64)
        H, _ = cv2.findHomography(src, dst, 0)
        errors = {}
        if len(ids) >= 5:  # leave-one-out: how well does each marker match when not used for fitting
            for k, mid in enumerate(ids):
                keep = [j for j in range(len(ids)) if j != k]
                Hk, _ = cv2.findHomography(src[keep], dst[keep], 0)
                p = Hk @ np.array([*src[k], 1.0])
                errors[mid] = 1000.0 * math.dist((p[0] / p[2], p[1] / p[2]), dst[k])
        else:
            for k, mid in enumerate(ids):
                p = H @ np.array([*src[k], 1.0])
                errors[mid] = 1000.0 * math.dist((p[0] / p[2], p[1] / p[2]), dst[k])
        return cls(H, image_size, camera_height_m, marker_px={i: marker_px[i] for i in ids},
                   fit_errors_mm=errors, **kwargs)

    @classmethod
    def synthetic(cls, image_size=(1920, 1080), px_per_m=900.0, camera_height_m=1.3):
        """Camera centred above the base, image as the person at the front sees the table:
        front edge (+x) at the bottom, +y (the person's right) on the right."""
        w, h = image_size
        s = px_per_m
        xy_to_px = np.array([[0.0, s, w / 2.0], [s, 0.0, h / 2.0], [0.0, 0.0, 1.0]])
        return cls(np.linalg.inv(xy_to_px), image_size, camera_height_m, source="synthetic")

    def to_dict(self):
        return {
            "H": self.H.tolist(),
            "image_size": list(self.image_size),
            "camera_height_m": self.camera_height,
            "marker_px": {k: list(v) for k, v in self.marker_px.items()},
            "table_z": self.table_z,
            "source": self.source,
            "fit_errors_mm": {k: round(v, 2) for k, v in self.fit_errors_mm.items()},
            "down_rpy": self.down_rpy,
            "undistorted": self.undistorted,
        }

    def save(self, path):
        Path(path).write_text(yaml.safe_dump(self.to_dict(), sort_keys=False), encoding="utf-8")

    @classmethod
    def load(cls, path):
        d = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls(d["H"], d["image_size"], d["camera_height_m"], marker_px=d.get("marker_px"),
                   table_z=d.get("table_z", 0.0), source=d.get("source", "file"),
                   fit_errors_mm=d.get("fit_errors_mm"), down_rpy=d.get("down_rpy"),
                   undistorted=d.get("undistorted"))
