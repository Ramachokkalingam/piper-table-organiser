"""Lens model of the webcam (camera matrix + distortion) so straight table edges come out straight.

A cheap webcam bends the image towards the corners (barrel distortion). The table homography in
calib.py assumes a pinhole camera, so without this the positions of items near the edges are off
by a centimetre or more. Calibrate once with a printed chessboard:
    python -m organiser.tools.lens_calibrate
It writes organiser/config/lens.yaml; Camera then undistorts every frame before anything else
sees it. Redo the marker calibration (calibrate.py) afterwards: the pixels have moved.
"""
import math
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

PATTERN = (9, 6)          # inner corners of the printed chessboard (10 x 7 squares)
SQUARE_M = 0.020          # printed square size


class Lens:
    def __init__(self, K, dist, image_size, rms=0.0, frames=0, source=""):
        self.K = np.asarray(K, dtype=np.float64).reshape(3, 3)
        self.dist = np.asarray(dist, dtype=np.float64).reshape(-1)
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.rms = float(rms)
        self.frames = int(frames)
        self.source = source
        self._maps = None

    # ------------------------------------------------------------- use

    def for_size(self, size):
        """The same lens at another frame size (the camera matrix scales, the distortion does not)."""
        size = (int(size[0]), int(size[1]))
        if size == self.image_size:
            return self
        sx, sy = size[0] / self.image_size[0], size[1] / self.image_size[1]
        if abs(sx - sy) > 0.01 * max(sx, sy):
            raise ValueError(f"lens.yaml was made at {self.image_size[0]}x{self.image_size[1]}, the camera gives "
                             f"{size[0]}x{size[1]} (another shape): rerun organiser.tools.lens_calibrate")
        K = self.K.copy()
        K[0, 0] *= sx
        K[0, 2] *= sx
        K[1, 1] *= sy
        K[1, 2] *= sy
        return Lens(K, self.dist, size, self.rms, self.frames, self.source)

    def _ensure_maps(self):
        if self._maps is None:
            w, h = self.image_size
            # alpha = 1 keeps every source pixel (black corners) so no part of the table is cropped away
            new_K, _roi = cv2.getOptimalNewCameraMatrix(self.K, self.dist, (w, h), 1.0, (w, h))
            m1, m2 = cv2.initUndistortRectifyMap(self.K, self.dist, None, new_K, (w, h), cv2.CV_16SC2)
            self._maps = (m1, m2, new_K)
        return self._maps

    @property
    def new_K(self):
        return self._ensure_maps()[2]

    def undistort(self, frame):
        m1, m2, _ = self._ensure_maps()
        return cv2.remap(frame, m1, m2, cv2.INTER_LINEAR)

    def undistort_points(self, points_px):
        """Pixels of the raw frame -> pixels of the undistorted frame."""
        pts = np.asarray(points_px, dtype=np.float64).reshape(-1, 1, 2)
        out = cv2.undistortPoints(pts, self.K, self.dist, P=self.new_K)
        return out.reshape(-1, 2)

    # ------------------------------------------------------------- io

    def to_dict(self):
        return {
            "K": self.K.tolist(), "dist": self.dist.tolist(), "image_size": list(self.image_size),
            "rms_px": round(self.rms, 4), "frames": self.frames, "source": self.source,
        }

    def save(self, path):
        Path(path).write_text(yaml.safe_dump(self.to_dict(), sort_keys=False), encoding="utf-8")

    @classmethod
    def load(cls, path):
        d = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls(d["K"], d["dist"], d["image_size"], d.get("rms_px", 0.0), d.get("frames", 0), d.get("source", ""))

    @classmethod
    def load_if_exists(cls, path):
        path = Path(path)
        return cls.load(path) if path.exists() else None


# ---------------------------------------------------------------- calibration


def find_chessboard(frame, pattern=PATTERN):
    """Sub-pixel corners (N x 2) of the chessboard in the frame, or None."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    ok, corners = cv2.findChessboardCornersSB(gray, pattern, cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not ok or corners is None:
        return None
    return corners.reshape(-1, 2).astype(np.float32)


def board_points(pattern=PATTERN, square_m=SQUARE_M):
    """3-D corner positions on the board (z = 0), in the order find_chessboard returns them."""
    cols, rows = pattern
    pts = np.zeros((rows * cols, 3), np.float32)
    pts[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_m
    return pts


def calibrate(corner_sets, image_size, pattern=PATTERN, square_m=SQUARE_M, source="chessboard"):
    """Fit the lens from several views of the board. Returns a Lens (rms = reprojection error in pixels)."""
    if len(corner_sets) < 6:
        raise ValueError(f"need at least 6 views of the board, have {len(corner_sets)}")
    objp = board_points(pattern, square_m)
    obj = [objp for _ in corner_sets]
    img = [np.asarray(c, dtype=np.float32).reshape(-1, 1, 2) for c in corner_sets]
    w, h = image_size
    K0 = np.array([[w, 0.0, w / 2.0], [0.0, w, h / 2.0], [0.0, 0.0, 1.0]])
    rms, K, dist, _rvecs, _tvecs = cv2.calibrateCamera(
        obj, img, (int(w), int(h)), K0, None,
        flags=cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST)
    return Lens(K, dist, image_size, rms, len(corner_sets), source)


def view_is_new(corners, accepted, min_shift_px=40.0):
    """True when this view of the board differs enough from the ones already kept."""
    for prev in accepted:
        if float(np.mean(np.linalg.norm(corners - prev, axis=1))) < min_shift_px:
            return False
    return True


def coverage_hint(corner_sets, image_size):
    """Which parts of the image have not seen the board yet (lens distortion shows at the edges)."""
    w, h = image_size
    seen = set()
    for corners in corner_sets:
        for u, v in corners:
            seen.add((min(2, int(3 * u / w)), min(2, int(3 * v / h))))
    names = {(0, 0): "top left", (1, 0): "top", (2, 0): "top right", (0, 1): "left", (1, 1): "centre",
             (2, 1): "right", (0, 2): "bottom left", (1, 2): "bottom", (2, 2): "bottom right"}
    return [names[k] for k in sorted(names) if k not in seen]


def make_chessboard_sheet(path, pattern=PATTERN, square_mm=1000 * SQUARE_M, dpi=300):
    """Printable A4 chessboard (portrait). Print at 100 %: each square must measure square_mm."""
    mm = dpi / 25.4
    page = np.full((int(297 * mm), int(210 * mm)), 255, np.uint8)
    cols, rows = pattern[0] + 1, pattern[1] + 1
    size = int(round(square_mm * mm))
    x0 = (page.shape[1] - cols * size) // 2
    y0 = int(40 * mm)
    for r in range(rows):
        for c in range(cols):
            if (r + c) % 2 == 0:
                page[y0 + r * size:y0 + (r + 1) * size, x0 + c * size:x0 + (c + 1) * size] = 0
    cv2.putText(page, f"Print at 100% scale. Each square must measure {square_mm:.0f} mm.",
                (int(12 * mm), int(265 * mm)), cv2.FONT_HERSHEY_SIMPLEX, 1.4, 0, 3)
    cv2.putText(page, "Tape it to something flat (a book). Show it to the camera from many angles.",
                (int(12 * mm), int(275 * mm)), cv2.FONT_HERSHEY_SIMPLEX, 1.1, 0, 2)
    cv2.imwrite(str(path), page)
    return path


def describe(lens):
    fx, fy = lens.K[0, 0], lens.K[1, 1]
    w, h = lens.image_size
    hfov = math.degrees(2 * math.atan(w / (2 * fx)))
    k1 = lens.dist[0] if len(lens.dist) else 0.0
    kind = "barrel" if k1 < -0.02 else "pincushion" if k1 > 0.02 else "almost none"
    return (f"{w}x{h}, focal {fx:.0f}/{fy:.0f} px, horizontal field of view {hfov:.0f} deg, "
            f"distortion k1={k1:+.3f} ({kind}), reprojection error {lens.rms:.2f} px from {lens.frames} views, "
            f"{time.strftime('%Y-%m-%d')}")
