"""Which cameras this PC has, and a test picture from each (no arm, no network).

    .venv\\Scripts\\python.exe -m organiser.tools.camera_probe
    .venv\\Scripts\\python.exe -m organiser.tools.camera_probe --save      # also writes logs/camera_<index>.jpg

Use it to find the index of the overhead webcam (put it in settings.yaml camera.index, or leave
"auto"), and to check the picture is bright and sharp enough before calibrating.
"""
import argparse
import time
from pathlib import Path

import cv2

from ..camera import Camera, choose_camera, frame_health, probe_cameras
from ..config import load_config

OUT = Path(__file__).resolve().parents[2] / "logs"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--save", action="store_true", help="save a test picture of every camera into logs/")
    args = parser.parse_args()

    cfg = load_config()
    c = cfg.section("camera")
    print("Looking for cameras (indices 0-5)...")
    probes = probe_cameras()
    if not probes:
        raise SystemExit("No camera opened. Plug in the webcam, close other apps using it (Teams, Camera), retry.")
    for p in probes:
        print(f"  index {p['index']}: {'works' if p['ok'] else 'opens but gives no picture'}, "
              f"default {p['width']}x{p['height']} via {p['backend']}")
    auto = choose_camera(probes, c.get("prefer", "external"))
    print(f"\nsettings.yaml camera.index is {c.get('index', 'auto')!r}; 'auto' would pick index {auto}.")

    for p in probes:
        if not p["ok"]:
            continue
        try:
            cam = Camera(p["index"], c.get("width", 1920), c.get("height", 1080), "full", log=lambda *_: None)
        except RuntimeError as exc:
            print(f"  index {p['index']}: {exc}")
            continue
        try:
            cam.wait_first_frame()
            time.sleep(1.5)                      # let auto exposure settle
            frame, _t = cam.latest()
            health = frame_health(frame)
            print(f"\nindex {p['index']}: best size {cam.size[0]}x{cam.size[1]} ({cam.backend}); picture "
                  f"{health['verdict']} (brightness {health['brightness']}, sharpness {health['sharpness']}, "
                  f"glare {100 * health['clipped']:.1f}% of pixels)")
            if args.save:
                OUT.mkdir(exist_ok=True)
                path = OUT / f"camera_{p['index']}.jpg"
                cv2.imwrite(str(path), frame)
                print(f"  saved {path}")
        finally:
            cam.close()
    print("\nTips: 'too dark' -> more light or set camera.manual_exposure; 'glare' -> move lamps so they do not "
          "reflect off the table into the lens; 'blurry' -> turn the focus ring or clean the lens.")


if __name__ == "__main__":
    main()
