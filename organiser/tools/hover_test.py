"""First real-arm motion test, run AT THE ARM with a hand near the power switch. It never grips.

    .venv\\Scripts\\python.exe -m organiser.tools.hover_test

Needs config/calib.yaml from the TOUCH calibration. Step by step (Enter before each move):
  rest -> ready -> above each calibration marker, gripper vertical 6 cm above the table
  -> a few reach points -> ready -> rest.
At each marker check: is the gripper tip right above the marker centre? Do the fingers close
along the front-back line (towards where people stand)? If they close left-right instead,
set finger_yaw_offset_deg: 90 in settings.yaml.
Ctrl+C at any time = electronic emergency stop (the arm sinks slowly, damped).
"""
import math

from ..arm import REST, ArmFault, ArmStopped, SafeArm
from ..calib import Calibration
from ..config import load_config
from ..geometry import Kinematics

HOVER_Z = 0.06


def main():
    cfg = load_config()
    path = cfg.config_dir / "calib.yaml"
    if not path.exists():
        raise SystemExit("No calib.yaml. Run:  .venv\\Scripts\\python.exe -m organiser.tools.calibrate --touch")
    calib = Calibration.load(path)
    if calib.source != "touched with the gripper":
        raise SystemExit("calib.yaml is not from the touch calibration; run calibrate --touch first.")
    a = cfg.section("arm")
    a["table_z"] = calib.table_z
    a["dry_run"] = True  # never below 5 cm, never grips
    kin = Kinematics(float(a.get("tcp_offset_m", 0.1425)))
    arm = SafeArm(cfg, kin)

    from ..layout import Layout
    from ..planner import Planner

    class NoCamera:  # the hover test does not use detection
        world = None

    layout = Layout(cfg)
    planner = Planner(cfg, arm, layout, NoCamera(), say=print, log=print, safety_gate=lambda: None)
    # Where the CAMERA (through the calibration) says each marker is: hovering there checks the whole chain.
    points = [(f"marker {mid}", *calib.pixel_to_xy(*calib.marker_px[mid])) for mid in sorted(calib.marker_px)]
    points += [("reach 0.40 m front", 0.40, 0.0), ("reach 0.40 m on the person's right", 0.0, 0.40),
               ("reach 0.40 m on the person's left", 0.0, -0.40)]

    plan = []
    for name, x, y in points:
        z = calib.table_z + HOVER_Z
        q_down, yaw, _ = kin.ik_down(x, y, z, arm.yaw_for_closing(0.0), arm.R_down, planner.q_ready, 0.0)
        q_lift, _, _ = kin.ik_down(x, y, planner.lift_z, yaw if yaw is not None else 0.0, arm.R_down,
                                   q_down or planner.q_ready, planner.max_tilt)
        if q_down is None or q_lift is None:
            print(f"  {name}: not reachable by the offline model, skipped")
            continue
        plan.append((name, q_lift, q_down))

    try:
        arm.start()
        print(f"Arm: {arm.status}")
        input("Clear the table around the arm. Press Enter to move to READY... ")
        arm.move_joints(planner.q_ready, "ready")
        for name, q_lift, q_down in plan:
            input(f"Enter: go above {name}... ")
            planner._jmove(q_lift, f"lift over {name}")
            planner._jmove(q_down, f"{HOVER_Z * 100:.0f} cm above {name}", min_z=calib.table_z + HOVER_Z - 0.01)
            x, y = arm.tcp_xy()
            print(f"  Now above {name}: arm says x={x:.3f} y={y:.3f}. Check the tip is over the target "
                  "and the fingers close along the front-back line.")
            arm.move_joints(q_lift, "lift")
        input("Enter: back to READY and REST... ")
        planner._jmove(planner.q_ready, "ready")
        arm.move_joints(list(REST), "rest")
        print("Back at rest.")
    except KeyboardInterrupt:
        print("\nCtrl+C -> emergency stop")
        arm.request_stop()
    except (ArmFault, ArmStopped) as exc:
        print(f"STOPPED: {exc}")
    finally:
        arm.shutdown()


if __name__ == "__main__":
    main()
