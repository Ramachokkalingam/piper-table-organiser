"""Measure the webcam's lens distortion with a printed chessboard. Writes organiser/config/lens.yaml.

    .venv\\Scripts\\python.exe -m organiser.tools.lens_calibrate --sheet    # writes config/chessboard_A4.png to print
    .venv\\Scripts\\python.exe -m organiser.tools.lens_calibrate            # live: hold the board under the camera

Cheap webcams bend straight lines near the edges of the picture, which puts items there 1-3 cm
away from where they really are. This fixes that in software. No arm needed.

1. Print config/chessboard_A4.png at 100 % (each square 20 mm), tape it flat on a book.
2. Run this with the camera in its final place. Hold the board in view and move it around:
   centre, all four corners and edges of the picture, tilted a little each way. The script keeps a
   view automatically when the board is found and it differs from the views already kept.
3. After 15 views (or press Ctrl+C after at least 8) it fits the lens and saves lens.yaml.
4. Redo the marker calibration afterwards (calibrate.py): the picture has changed.
"""
import argparse
import time

from ..camera import camera_from_config
from ..config import load_config
from ..lens import (PATTERN, SQUARE_M, calibrate, coverage_hint, describe, find_chessboard, make_chessboard_sheet,
                    view_is_new)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sheet", action="store_true", help="only write the printable chessboard")
    parser.add_argument("--views", type=int, default=15, help="views to collect (default 15)")
    parser.add_argument("--camera", type=int, default=None, help="camera index (overrides settings.yaml)")
    parser.add_argument("--square-mm", type=float, default=1000 * SQUARE_M, help="printed square size")
    args = parser.parse_args()

    cfg = load_config()
    if args.sheet:
        path = make_chessboard_sheet(cfg.config_dir / "chessboard_A4.png", square_mm=args.square_mm)
        print(f"Wrote {path}. Print it at 100 % and check one square measures {args.square_mm:.0f} mm.")
        return

    camera = camera_from_config(cfg, index=args.camera, use_lens=False)   # measure the RAW lens
    print(f"Camera {camera.index}: {camera.size[0]}x{camera.size[1]}. Hold the chessboard in view and move it "
          "slowly around the whole picture (Ctrl+C to finish early).")
    kept = []
    last_hint = 0.0
    try:
        while len(kept) < args.views:
            frame, _t = camera.latest()
            if frame is None:
                time.sleep(0.05)
                continue
            corners = find_chessboard(frame, PATTERN)
            if corners is not None and view_is_new(corners, kept):
                kept.append(corners)
                print(f"  view {len(kept)}/{args.views} kept")
            if time.time() - last_hint > 6.0 and kept:
                last_hint = time.time()
                missing = coverage_hint(kept, camera.size)
                if missing:
                    print(f"  still missing views near: {', '.join(missing)}")
            time.sleep(0.15)
    except KeyboardInterrupt:
        print()
    finally:
        camera.close()
    if len(kept) < 8:
        raise SystemExit(f"Only {len(kept)} views; need at least 8. Nothing saved.")
    lens = calibrate(kept, camera.size, PATTERN, args.square_mm / 1000.0, source=f"chessboard, camera {camera.index}")
    print("Lens:", describe(lens))
    if lens.rms > 1.0:
        print("WARNING: reprojection error above 1 px. The board may be bent or the print scaled; consider redoing.")
    path = cfg.config_dir / cfg.section("camera").get("lens_file", "lens.yaml")
    lens.save(path)
    print(f"Saved {path}. Now redo:  .venv\\Scripts\\python.exe -m organiser.tools.calibrate --measured  (or --touch)")


if __name__ == "__main__":
    main()
