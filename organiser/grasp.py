"""Where and how to grip an item seen from above (all in table metres)."""
import math
from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import point_in_polygon

FINGER_THICKNESS = 0.012   # m, across the closing direction
FINGER_DEPTH = 0.020       # m, along the item axis


@dataclass
class Grasp:
    x: float
    y: float
    closing_angle: float    # direction the fingers close along (rad), across the item's long axis
    item_width: float       # measured width between the fingers' contact lines (m)
    open_width: float       # how far to open before descending (m)


def _local_mask(polygon, cx, cy, axis, half_extent=0.2, mm=0.001):
    """Rasterise polygon into a 1 mm grid in item coordinates (u along axis, v across)."""
    c, s = math.cos(axis), math.sin(axis)
    pts = np.asarray(polygon, dtype=float) - (cx, cy)
    u = pts[:, 0] * c + pts[:, 1] * s
    v = -pts[:, 0] * s + pts[:, 1] * c
    n = int(2 * half_extent / mm) + 1
    rows = (u + half_extent) / mm       # mask rows run along the item axis
    cols = (v + half_extent) / mm       # mask columns run across it
    mask = np.zeros((n, n), np.uint8)
    cv2.fillPoly(mask, [np.round(np.stack([cols, rows], axis=1)).astype(np.int32)], 1)  # points are (x=col, y=row)
    return mask, half_extent, mm


def width_across(polygon, cx, cy, axis, offset, band=0.002):
    """Item width (m) across the axis, measured offset metres along the axis from (cx, cy)."""
    mask, half, mm = _local_mask(polygon, cx, cy, axis)
    widths = []
    for du in np.arange(-band, band + 1e-9, mm):
        row = int(round((offset + du + half) / mm))
        if 0 <= row < mask.shape[0]:
            filled = np.flatnonzero(mask[row])
            widths.append(0.0 if filled.size == 0 else (filled[-1] - filled[0] + 1) * mm)
    return max(widths) if widths else 0.0


def _fingers_clear(x, y, closing, open_width, other_polygons):
    cu, su = math.cos(closing), math.sin(closing)          # closing direction
    ca, sa = -su, cu                                       # item axis direction
    for side in (-1.0, 1.0):
        centre = open_width / 2.0 + FINGER_THICKNESS / 2.0
        for dv in np.linspace(-FINGER_THICKNESS / 2, FINGER_THICKNESS / 2, 3):
            for du in np.linspace(-FINGER_DEPTH / 2, FINGER_DEPTH / 2, 5):
                px = x + side * (centre + dv) * cu + du * ca
                py = y + side * (centre + dv) * su + du * sa
                if any(point_in_polygon(px, py, poly) for poly in other_polygons):
                    return False
    return True


def plan_grasp(polygon, cx, cy, axis, other_polygons, max_width=0.060, gripper_open=0.070,
               margin=0.020, search=0.05, step=0.01):
    """Best top-down grasp of the item, or a reason string why there is none.

    Tries points along the long axis, nearest the centroid first (best balance), and keeps the first
    where the item is narrow enough and the open fingers do not land on a neighbouring item.
    """
    closing = axis + math.pi / 2.0
    offsets = [0.0]
    k = step
    while k <= search + 1e-9:
        offsets += [k, -k]
        k += step
    too_wide = blocked = 0
    for off in offsets:
        w = width_across(polygon, cx, cy, axis, off)
        if w <= 0.0:
            continue
        if w > max_width:
            too_wide += 1
            continue
        open_width = min(gripper_open, max(w + margin, 0.03))
        gx, gy = cx + off * math.cos(axis), cy + off * math.sin(axis)
        if not _fingers_clear(gx, gy, closing, open_width, other_polygons):
            blocked += 1
            continue
        return Grasp(gx, gy, closing, w, open_width)
    if blocked:
        return "something next to it is in the way of my fingers"
    if too_wide:
        return "it is too wide for my gripper"
    return "I could not work out how to hold it"
