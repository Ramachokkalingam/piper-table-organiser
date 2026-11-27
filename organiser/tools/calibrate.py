"""Calibrate camera pixels -> arm coordinates. Writes organiser/config/calib.yaml.

    .venv\\Scripts\\python.exe -m organiser.tools.calibrate --measured
        Camera only. Uses the marker positions you measured with a tape (layout.yaml -> markers).
        Good enough to see items in arm coordinates on Day 1; NOT for real picks.

    .venv\\Scripts\\python.exe -m organiser.tools.calibrate --touch
        Camera + arm. The arm is only READ (no enable, no motion commands). In teaching mode you
        guide the closed gripper tip onto the centre of each marker, gripper pointing straight down.
        Also measures the table height and the "gripper down" orientation.
"""
import argparse
import math
import time

import numpy as np

from ..calib import Calibration, average_markers
from ..camera import camera_from_config
from ..config import load_config
from ..geometry import R_to_rpy, rpy_to_R
from ..layout import Layout


def read_tcp(robot, seconds=0.5):
    poses = []
    end = time.time() + seconds
    while time.time() < end:
        tcp = robot.get_tcp_pose()
        if tcp is not None:
            poses.append(tcp.msg)
        time.sleep(0.02)
    if not poses:
        raise RuntimeError("no pose feedback from the arm")
    return poses


def mean_rotation(rotations):
    U, _s, Vt = np.linalg.svd(sum(rotations))
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    return R


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--measured", action="store_true")
    mode.add_argument("--touch", action="store_true")
    parser.add_argument("--camera", type=int, default=None, help="camera index (overrides settings.yaml)")
    args = parser.parse_args()

    cfg = load_config()
    layout = Layout(cfg)
    cam_cfg = cfg.section("camera")
    camera = camera_from_config(cfg, index=args.camera)
    undistorted = camera.lens is not None
    print(f"Camera {camera.index}: {camera.size[0]}x{camera.size[1]}"
          f"{', lens corrected' if undistorted else ', NO lens correction (run organiser.tools.lens_calibrate first for better accuracy)'}."
          " Reading markers (keep hands off the table)...")
    marker_px = average_markers(camera, frames=15)
    camera.close()
    print("Markers seen:", {k: tuple(round(c) for c in v) for k, v in sorted(marker_px.items())} or "none")
    if len(marker_px) < 4:
        raise SystemExit("Need at least 4 markers in view. Check they are flat, lit and not covered.")

    height = float(cam_cfg.get("height_above_table_m", 1.3))
    if args.measured:
        calib = Calibration.fit(marker_px, layout.markers, camera.size, height,
                                source="measured with a tape (approximate)", undistorted=undistorted)
    else:
        from piper_connect import connect_piper

        robot, fw = connect_piper()
        robot.set_tcp_offset([0.0, 0.0, float(cfg.section("arm").get("tcp_offset_m", 0.1425)), 0.0, 0.0, 0.0])
        print(f"Arm connected (firmware {fw['software_version']}). This script only READS the arm.")
        print("Press the arm's teach button so you can move it by hand. Close the gripper.")
        touched, rotations, heights = {}, [], []
        try:
            for mid in sorted(marker_px):
                while True:                      # repeat THIS marker until a reading is kept
                    input(f"
Guide the gripper tip onto the CENTRE of marker {mid}, gripper pointing straight down. "
                          "Hold it still and press Enter... ")
                    poses = read_tcp(robot)
                    x, y, z = np.mean([p[:3] for p in poses], axis=0)
                    R = rpy_to_R(*poses[-1][3:])
                    tilt = math.degrees(math.acos(max(-1.0, min(1.0, -R[2, 2]))))
                    print(f"  marker {mid}: x={x:.4f} y={y:.4f} z={z:.4f} m, gripper tilt {tilt:.1f} deg from vertical")
                    if tilt > 8:
                        print("  WARNING: gripper not vertical; the point may be off. Press Enter to redo or type 'k' to keep.")
                        if input().strip().lower() != "k":
                            continue
                    break
                touched[mid] = (float(x), float(y))
                heights.append(float(z))
                rotations.append(R)
        finally:
            robot.disconnect()
        print("\nNow move the arm back to its folded rest pose by hand and press the teach button again.")
        down = mean_rotation(rotations)
        down_rpy = [round(v, 4) for v in R_to_rpy(down)]
        calib = Calibration.fit(marker_px, touched, camera.size, height, table_z=float(np.mean(heights)),
                                source="touched with the gripper", down_rpy=down_rpy, undistorted=undistorted)
        print(f"Table surface z (base frame): {calib.table_z:.4f} m")
        print(f"Measured 'gripper down' orientation: down_rpy: {down_rpy}  "
              f"(settings.yaml has {cfg.section('arm').get('down_rpy')}; copy it there if they differ a lot)")

    print("Marker fit errors (mm):", {k: round(v, 1) for k, v in calib.fit_errors_mm.items()})
    worst = max(calib.fit_errors_mm.values()) if calib.fit_errors_mm else 0.0
    if worst > 5.0:
        print(f"WARNING: worst marker error {worst:.1f} mm (> 5 mm). Check marker positions / redo the touches.")
    path = cfg.config_dir / "calib.yaml"
    calib.save(path)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
