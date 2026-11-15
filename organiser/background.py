"""Empty-table reference image -> what lies on the table that the detector did not name.

The AI detector only reports the items in items.yaml. Everything else (a phone, a coffee mug, a
bag of screws, a new tool) is invisible to it, so the planner could happily lay the pliers down
on top of it. This module compares the live frame with a stored picture of the EMPTY table:
- blobs(): outlines of everything that differs from the empty table ("unknown objects"), which
  the web page shows in grey and the organiser can be taught names for ("Piper, this is a hex key");
- occupancy(): how much of a footprint is covered by anything at all, used before placing.

Learn the reference with the table cleared ("Piper, the table is empty" or the web button). It is
saved as config/background.jpg and reloaded on the next start. Brightness is normalised before
the comparison, so the lights dimming a little does not turn the whole table into one blob.
"""
import math
from pathlib import Path

import cv2
import numpy as np

from .geometry import polygon_centroid, wrap_half_pi

UNKNOWN_HEIGHT_M = 0.02    # guessed height of an unknown object, for the parallax correction
MARKER_SIZE_M = 0.05
INVALID_FRACTION = 0.55    # more of the table than this "changed" = the lighting changed, not the table
EXCLUDE_MARGIN_M = 0.012   # margin cut around each named thing (its blurred edge, outline error, shadow)


class Blob:
    """Something on the table the detector did not name."""

    def __init__(self, polygon_px, polygon_xy, area_px):
        self.polygon_px = polygon_px
        self.polygon_xy = polygon_xy
        self.area_px = area_px
        self.x, self.y = polygon_centroid(polygon_xy)
        (_cx, _cy), (w, h), angle = cv2.minAreaRect(np.asarray(polygon_xy, dtype=np.float32))
        axis = math.radians(angle) if w >= h else math.radians(angle) + math.pi / 2.0
        self.axis = wrap_half_pi(axis)
        self.length = float(max(w, h))
        self.width = float(min(w, h))

    @property
    def area_m2(self):
        return self.length * self.width

    def __repr__(self):
        return f"Blob({self.x:.3f}, {self.y:.3f}, {1000 * self.length:.0f}x{1000 * self.width:.0f} mm)"


class TableBackground:
    def __init__(self, calib, layout, path, diff_threshold=30, min_area_m2=0.0008, blur_px=5):
        self.calib = calib
        self.layout = layout
        self.path = Path(path)
        self.diff_threshold = int(diff_threshold)
        self.min_area_m2 = float(min_area_m2)
        self.blur_px = int(blur_px) | 1
        self.reference = None
        self.status = "no empty-table picture yet"
        self._table_mask = None
        if self.path.exists():
            self.reference = cv2.imread(str(self.path))
            if self.reference is not None:
                self.status = "loaded"

    # ------------------------------------------------------------- reference

    @property
    def ready(self):
        return self.reference is not None

    def learn(self, frames):
        """Median of several frames of the EMPTY table (median drops a hand passing through)."""
        frames = [f for f in frames if f is not None]
        if not frames:
            raise ValueError("no frames")
        stack = np.stack(frames).astype(np.float32)
        self.reference = np.median(stack, axis=0).astype(np.uint8)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(self.path), self.reference, [cv2.IMWRITE_JPEG_QUALITY, 95])
        self.status = "learned"
        self._table_mask = None
        return self.reference

    def forget(self):
        self.reference = None
        self.status = "forgotten"
        if self.path.exists():
            self.path.unlink()

    # ------------------------------------------------------------- masks

    def table_mask(self, shape):
        """Pixels that belong to the table top, minus the arm base and the calibration markers."""
        if self._table_mask is not None and self._table_mask.shape[:2] == shape[:2]:
            return self._table_mask
        h, w = shape[:2]
        mask = np.zeros((h, w), np.uint8)
        half = self.layout.half
        table = self.calib.polygon_to_px([[half, half], [half, -half], [-half, -half], [-half, half]])
        cv2.fillPoly(mask, [np.int32(table)], 255)
        base = self.calib.polygon_to_px(_circle(0.0, 0.0, 0.11))
        cv2.fillPoly(mask, [np.int32(base)], 0)
        s = MARKER_SIZE_M * 0.9
        for mx, my in self.layout.markers.values():
            quad = self.calib.polygon_to_px([[mx + s, my + s], [mx + s, my - s], [mx - s, my - s], [mx - s, my + s]])
            cv2.fillPoly(mask, [np.int32(quad)], 0)
        self._table_mask = mask
        return mask

    def foreground(self, frame, exclude_polygons_px=()):
        """(mask, fraction): uint8 mask of pixels that differ from the empty table, and its share of the table."""
        if not self.ready:
            raise RuntimeError("no empty-table reference")
        ref = self.reference
        if ref.shape != frame.shape:
            ref = cv2.resize(ref, (frame.shape[1], frame.shape[0]))
        table = self.table_mask(frame.shape)
        # brightness normalisation: match the frame's mean over the table to the reference's
        gray_now = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray_ref = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
        # median of per-pixel ratios: a big dark object on the table barely moves it (a mean would)
        sel = table[::4, ::4] > 0
        now_px = gray_now[::4, ::4][sel].astype(np.float32)
        ref_px = gray_ref[::4, ::4][sel].astype(np.float32)
        ok = now_px > 8
        gain = float(np.median(ref_px[ok] / now_px[ok])) if ok.any() else 1.0
        adjusted = cv2.convertScaleAbs(frame, alpha=float(np.clip(gain, 0.5, 2.0)), beta=0.0)
        diff = cv2.absdiff(cv2.GaussianBlur(adjusted, (self.blur_px, self.blur_px), 0),
                           cv2.GaussianBlur(ref, (self.blur_px, self.blur_px), 0))
        diff = diff.max(axis=2)
        _ret, mask = cv2.threshold(diff, self.diff_threshold, 255, cv2.THRESH_BINARY)
        mask = cv2.bitwise_and(mask, table)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        # cut out the named things with a margin: their blurred edges and shadows are not new objects
        margin_px = max(3, int(round(2 * EXCLUDE_MARGIN_M * self._px_per_m())))
        for poly in exclude_polygons_px:
            pts = np.int32(np.round(poly))
            cv2.fillPoly(mask, [pts], 0)
            cv2.polylines(mask, [pts], True, 0, margin_px)
        table_px = int(cv2.countNonZero(table)) or 1
        fraction = cv2.countNonZero(mask) / table_px
        return mask, fraction

    def _px_per_m(self):
        a = self.calib.xy_to_pixel(0.0, 0.0)
        b = self.calib.xy_to_pixel(0.1, 0.0)
        return math.dist(a, b) / 0.1

    # ------------------------------------------------------------- results

    def blobs(self, frame, exclude_polygons_px=()):
        """Unknown objects on the table. exclude_polygons_px: outlines (pixels) of things already named
        (detected items, hands, the arm) which are cut out of the mask first."""
        mask, fraction = self.foreground(frame, exclude_polygons_px)
        if fraction > INVALID_FRACTION:
            self.status = f"ignored: {100 * fraction:.0f}% of the table differs from the empty picture (lighting changed? relearn it)"
            return [], mask
        self.status = "ok"
        contours, _h = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        found = []
        for contour in contours:
            if len(contour) < 3:
                continue
            approx = cv2.approxPolyDP(contour, 2.0, True).reshape(-1, 2)
            if len(approx) < 3:
                continue
            polygon_px = [[float(u), float(v)] for u, v in approx]
            polygon_xy = self.calib.polygon_to_xy(polygon_px, UNKNOWN_HEIGHT_M)
            blob = Blob(polygon_px, polygon_xy, float(cv2.contourArea(contour)))
            if blob.area_m2 >= self.min_area_m2 and blob.width >= 0.012:
                found.append(blob)
        found.sort(key=lambda b: -b.area_m2)
        return found, mask

    def occupancy(self, polygon_xy, mask, height=0.0):
        """Share (0..1) of a table footprint covered by foreground in a mask from foreground()/blobs()."""
        poly = np.int32(self.calib.polygon_to_px(polygon_xy, height))
        region = np.zeros(mask.shape[:2], np.uint8)
        cv2.fillPoly(region, [poly], 255)
        total = cv2.countNonZero(region)
        if total == 0:
            return 0.0
        return cv2.countNonZero(cv2.bitwise_and(region, mask)) / total


def _circle(cx, cy, r, n=48):
    return [[cx + r * math.cos(t), cy + r * math.sin(t)] for t in np.linspace(0, 2 * math.pi, n, endpoint=False)]
