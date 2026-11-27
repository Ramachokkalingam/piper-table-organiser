"""One-page health check of the whole setup. Read-only: it never enables or moves the arm.

    .venv\\Scripts\\python.exe -m organiser.tools.doctor            # camera, calibration, GPU server, microphone
    .venv\\Scripts\\python.exe -m organiser.tools.doctor --arm      # also read the arm's joints (no motion)

Prints OK / WARN / FAIL for each part and what to do about anything that is not OK.
"""
import argparse
import time

import requests

from ..config import load_config

RESULTS = []


def report(level, part, text, fix=""):
    RESULTS.append(level)
    mark = {"OK": "  OK  ", "WARN": " WARN ", "FAIL": " FAIL "}[level]
    print(f"[{mark}] {part}: {text}")
    if fix and level != "OK":
        print(f"         -> {fix}")


def check_config(cfg):
    from ..layout import Layout
    try:
        layout = Layout(cfg)
    except Exception as exc:
        report("FAIL", "config", f"layout.yaml does not load: {exc}", "fix the yaml syntax")
        return
    learned = [n for n, s in cfg.items.items() if s.learned]
    report("OK", "config", f"{len(cfg.items)} items ({len(learned)} taught), {len(layout.homes)} home spots, "
                           f"{len(layout.trays)} trays")
    c = cfg.section("camera")
    if c.get("eye", "full") != "full":
        report("WARN", "config", f"camera.eye is {c.get('eye')!r} (for a side-by-side stereo camera)",
               "with an ordinary webcam set camera.eye: full in settings.yaml")
    a = cfg.section("arm")
    report("OK" if a.get("dry_run", True) else "WARN", "arm settings",
           f"backend {a.get('backend', 'fake')}, dry_run {a.get('dry_run', True)}, speed {a.get('speed_percent')} %",
           "dry_run is off: the real arm will grip. Only after the hover test passed.")


def check_camera(cfg):
    from ..camera import camera_from_config, frame_health
    from ..calib import Calibration, detect_markers
    try:
        camera = camera_from_config(cfg, log=lambda *_: None)
    except Exception as exc:
        report("FAIL", "camera", str(exc), "run: python -m organiser.tools.camera_probe")
        return
    try:
        time.sleep(1.5)
        frame, _t = camera.latest()
        h = frame_health(frame)
        level = "OK" if h["verdict"] == "ok" else "WARN"
        report(level, "camera", f"index {camera.index}, {camera.size[0]}x{camera.size[1]} ({camera.backend}), "
                                f"picture {h['verdict']} (brightness {h['brightness']}, sharpness {h['sharpness']})",
               "improve the lighting / focus; see camera_probe tips")
        report("OK" if camera.lens else "WARN", "lens", "corrected with lens.yaml" if camera.lens else "no lens.yaml",
               "optional but better near the edges: python -m organiser.tools.lens_calibrate")
        markers = detect_markers(frame)
        report("OK" if len(markers) >= 4 else "FAIL" if not markers else "WARN", "markers",
               f"{len(markers)} of 4 calibration markers visible {sorted(markers)}",
               "uncover the markers / improve light; print with make_markers.py")
        path = cfg.config_dir / "calib.yaml"
        if not path.exists():
            report("FAIL", "calibration", "no calib.yaml", "run: python -m organiser.tools.calibrate --measured")
        else:
            try:
                calib = Calibration.load(path)
            except Exception as exc:
                report("FAIL", "calibration", f"calib.yaml is damaged ({exc})", "redo: python -m organiser.tools.calibrate")
                return
            problems = []
            if tuple(calib.image_size) != tuple(camera.size):
                problems.append(f"made at {calib.image_size[0]}x{calib.image_size[1]}, camera gives "
                                f"{camera.size[0]}x{camera.size[1]}")
            if calib.undistorted is not None and calib.undistorted != (camera.lens is not None):
                problems.append("lens correction changed since calibrating")
            status, msg = calib.check_markers(markers, float(cfg.section("perception").get("marker_bump_px", 8)))
            if status == "moved":
                problems.append(msg)
            worst = max(calib.fit_errors_mm.values()) if calib.fit_errors_mm else 0.0
            if problems:
                report("FAIL", "calibration", "; ".join(problems), "redo: python -m organiser.tools.calibrate")
            else:
                report("OK" if calib.source.startswith("touched") else "WARN", "calibration",
                       f"{calib.source}, worst marker error {worst:.1f} mm",
                       "fine for testing; do calibrate --touch before real picks")
        bg = cfg.config_dir / "background.jpg"
        report("OK" if bg.exists() else "WARN", "empty-table picture", "present" if bg.exists() else "missing",
               "clear the table and press 'Learn empty table' on the web page (finds unknown objects)")
    finally:
        camera.close()


def check_gpu(cfg):
    url = cfg.settings.get("gpu_server", "").rstrip("/")
    if not url:
        report("FAIL", "GPU server", "gpu_server is not set in settings.yaml")
        return
    try:
        start = time.perf_counter()
        resp = requests.get(f"{url}/health", timeout=4)
        resp.raise_for_status()
        info = resp.json()
        ms = 1000 * (time.perf_counter() - start)
        loaded = info.get("detector_loaded") and info.get("whisper_loaded")
        report("OK" if loaded else "WARN", "GPU server",
               f"{url} answers in {ms:.0f} ms; detector {info.get('detect_model')} "
               f"{'loaded' if info.get('detector_loaded') else 'NOT loaded'}, whisper {info.get('whisper_model')} "
               f"{'loaded' if info.get('whisper_loaded') else 'NOT loaded'}"
               + (f", device {info['device']}" if info.get("device") else ""),
               "models load on first use; wait or restart server.py")
    except Exception as exc:
        report("FAIL", "GPU server", f"{url} not reachable ({type(exc).__name__})",
               "start gpu_server/server.py on the GPU machine, check its IP and firewall port; "
               "or run it on this PC with DEVICE=cpu (slower)")


def check_microphone(cfg):
    v = cfg.section("voice")
    if not v.get("enabled", True):
        report("OK", "microphone", "voice disabled in settings.yaml")
        return
    try:
        import sounddevice as sd
        devices = [(i, d["name"]) for i, d in enumerate(sd.query_devices()) if d["max_input_channels"] > 0]
    except Exception as exc:
        report("FAIL", "microphone", f"sounddevice failed: {exc}")
        return
    want = (v.get("mic_name_contains") or "").lower()
    if want:
        match = [n for _i, n in devices if want in n.lower()]
        report("OK" if match else "WARN", "microphone",
               f"'{want}' -> {match[0] if match else 'not found, using the Windows default'}",
               "set voice.mic_name_contains to part of one of: " + "; ".join(n for _i, n in devices[:6]))
    else:
        report("OK", "microphone", f"Windows default input ({len(devices)} input devices)")


def check_arm():
    try:
        from piper_connect import connect_piper, preflight_problems
    except Exception as exc:
        report("FAIL", "arm", f"cannot import the arm SDK: {exc}")
        return
    try:
        robot, fw = connect_piper()
    except Exception as exc:
        report("FAIL", "arm", str(exc))
        return
    try:
        time.sleep(1.0)
        problems = preflight_problems(robot)
        joints = robot.get_joint_angles()
        deg = [round(a * 57.2958, 1) for a in joints.msg] if joints else None
        if problems:
            report("FAIL", "arm", f"firmware {fw['software_version']}, joints {deg}: " + "; ".join(problems),
                   "fold it to rest while powered off (see README), then retry")
        else:
            report("OK", "arm", f"firmware {fw['software_version']}, at rest, status NORMAL, joints {deg}")
    finally:
        robot.disconnect()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", action="store_true", help="also read the arm over USB-CAN (read-only)")
    args = parser.parse_args()
    try:
        cfg = load_config()
    except Exception as exc:
        report("FAIL", "config", f"a yaml file does not load: {exc}", "fix the yaml syntax in organiser/config")
        raise SystemExit(1)
    check_config(cfg)
    check_camera(cfg)
    check_gpu(cfg)
    check_microphone(cfg)
    if args.arm:
        check_arm()
    fails, warns = RESULTS.count("FAIL"), RESULTS.count("WARN")
    print(f"\n{fails} problem(s), {warns} warning(s).")
    raise SystemExit(1 if fails else 0)


if __name__ == "__main__":
    main()
