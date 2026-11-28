"""Gripper check, run at the arm. The arm joints do NOT move (it must be folded at rest).

    .venv\\Scripts\\python.exe -m organiser.tools.gripper_test
Opens and closes the gripper and checks the measured width, then grips something you hold
between the fingers to check "something is in the gripper" detection.
"""
import time

from piper_connect import connect_piper, preflight_problems

from ..config import load_config


def settle(grip, target, timeout=3.0):
    start, last, still = time.time(), None, time.time()
    while time.time() - start < timeout:
        status = grip.get_gripper_status()
        if status is not None:
            value = float(status.msg.value)
            if abs(value - target) < 0.002:
                return value
            if last is not None and abs(value - last) > 0.0005:
                still = time.time()
            elif time.time() - still > 0.4 and time.time() - start > 0.5:
                return value
            last = value
        time.sleep(0.05)
    return last


def main():
    arm = load_config().section("arm")
    force = float(arm.get("gripper_force_n", 1.5))
    robot, fw = connect_piper(gripper=True)
    time.sleep(1.0)
    try:
        problems = preflight_problems(robot)
        if problems:
            raise SystemExit("NOT RUNNING. Problems found:\n  - " + "\n  - ".join(problems))
        grip = robot.gripper
        input("Arm is at rest. Keep fingers clear of the gripper and press Enter to open/close it... ")
        for target in (0.05, 0.0, 0.07, 0.0):
            grip.move_gripper_m(value=target, force=force)
            value = settle(grip, target)
            ok = value is not None and abs(value - target) < 0.003
            print(f"  target {1000 * target:4.0f} mm -> measured {('%.1f' % (1000 * value)) if value is not None else '??'} mm"
                  f"  {'OK' if ok else 'MISMATCH'}")
        grip.move_gripper_m(value=0.06, force=force)
        settle(grip, 0.06)
        input("Hold a screwdriver handle between the open fingers and press Enter (it will close gently)... ")
        grip.move_gripper_m(value=0.0, force=force)
        value = settle(grip, 0.0)
        print(f"  closed on the object at {1000 * value:.1f} mm "
              f"({'grip detected' if value > float(arm.get('grasp_min_width_m', 0.003)) else 'NOTHING detected'})")
        grip.move_gripper_m(value=0.06, force=force)
        settle(grip, 0.06)
        input("Take the object out and press Enter to close the gripper... ")
        grip.move_gripper_m(value=0.0, force=force)
        settle(grip, 0.0)
    finally:
        robot.disconnect()


if __name__ == "__main__":
    main()
