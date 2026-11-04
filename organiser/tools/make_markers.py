"""Make a printable A4 sheet with the 4 calibration markers (ArUco 4x4, ids 0-3, 50 mm).

    .venv\\Scripts\\python.exe -m organiser.tools.make_markers      -> organiser/config/markers_A4.png

Print at 100 % scale (NOT "fit to page") and check that each black square measures 50 mm.
Cut them out and tape them flat at the positions in layout.yaml -> markers. The short ticks
around each marker point at its centre (that is the point to touch with the gripper tip).
"""
from pathlib import Path

import cv2
import numpy as np

from ..calib import ARUCO_DICT_ID

DPI = 300
MM = DPI / 25.4
OUT = Path(__file__).resolve().parents[1] / "config" / "markers_A4.png"


def main():
    page = np.full((int(297 * MM), int(210 * MM)), 255, np.uint8)
    dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICT_ID)
    size = int(round(50 * MM))
    for mid, (cx_mm, cy_mm) in enumerate([(55, 70), (155, 70), (55, 190), (155, 190)]):
        tile = cv2.aruco.generateImageMarker(dictionary, mid, size)
        x0, y0 = int(cx_mm * MM - size / 2), int(cy_mm * MM - size / 2)
        page[y0:y0 + size, x0:x0 + size] = tile
        cx, cy = int(cx_mm * MM), int(cy_mm * MM)
        gap, tick = int(4 * MM), int(8 * MM)
        half = size // 2
        for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
            a = (cx + dx * (half + gap), cy + dy * (half + gap))
            b = (cx + dx * (half + gap + tick), cy + dy * (half + gap + tick))
            cv2.line(page, a, b, 0, 4)
        cv2.rectangle(page, (x0 - int(15 * MM), y0 - int(15 * MM)),
                      (x0 + size + int(15 * MM), y0 + size + int(15 * MM)), 160, 2)  # cut line
        cv2.putText(page, f"ID {mid}", (x0, y0 + size + int(11 * MM)), cv2.FONT_HERSHEY_SIMPLEX, 2.2, 0, 5)
    cv2.putText(page, "Print at 100% scale. Each black square must measure 50 mm.",
                (int(12 * MM), int(280 * MM)), cv2.FONT_HERSHEY_SIMPLEX, 1.6, 0, 3)
    cv2.imwrite(str(OUT), page)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
