"""First motion test: small, slow joint moves that start and end at the folded rest pose.

The script refuses to move unless ALL of these hold:
- every joint reading is inside its range, and no joint or driver reports an error
- the arm status is NORMAL
- the arm starts at the rest pose (every joint within REST_TOL_DEG of 0)
Each move must really reach its target (checked against measured joint angles);
if one does not, the script stops sending moves.

SAFETY: clear the space around the arm and keep a hand near the power switch.
Ctrl+C triggers an electronic emergency stop (the arm sinks slowly, damped).
"""
import math
import sys
import time

from piper_connect import connect_piper, joint_problems, wait_until_reached

SPEED_PERCENT = 20     # keep it slow
REST = [0.0] * 6       # folded rest pose: joints 2 and 3 sit on their end stops
REST_TOL_DEG = 5.0

# Small moves around the rest pose (radians). Largest single change is 23 deg.
WAYPOINTS = [
    ("lift",       [0.0, 0.4, -0.4, 0.0, -0.3, 0.0]),
    ("turn left",  [0.2, 0.4, -0.4, 0.0, -0.3, 0.0]),
    ("turn right", [-0.2, 0.4, -0.4, 0.0, -0.3, 0.0]),
    ("centre",     [0.0, 0.4, -0.4, 0.0, -0.3, 0.0]),
    ("rest",       REST),
]


def fmt(joints):
    return "  ".join(f"J{i + 1}={math.degrees(a):6.1f}" for i, a in enumerate(joints))


def at_rest(joints, tol_deg):
    return all(abs(math.degrees(a)) <= tol_deg for a in joints)


def stop(robot, message):
    print(message)
    robot.disconnect()
    sys.exit(1)


robot, fw = connect_piper()
print(f"Connected. Firmware {fw['software_version']}")
time.sleep(1.0)  # let all feedback arrive

status = robot.get_arm_status()
joints = robot.get_joint_angles()
if status is None or joints is None:
    stop(robot, "No feedback from the arm. Nothing was sent.")
print(f"Current joints (deg): {fmt(joints.msg)}")

problems = joint_problems(robot)
if status.msg.arm_status != robot.ARM_STATUS.ArmStatus.NORMAL:
    problems.append(f"Arm status is {status.msg.arm_status}, not NORMAL.")
if not at_rest(joints.msg, REST_TOL_DEG):
    problems.append(
        f"Arm is not at the rest pose (all joints within {REST_TOL_DEG:.0f} deg of 0). "
        "Power the arm off, fold it to rest by hand while supporting it, power it on and rerun."
    )
if problems:
    stop(robot, "NOT MOVING. Problems found:\n  - " + "\n  - ".join(problems))

# After the teach button is used, the arm ignores program commands until reset.
# Reset cuts motor power, which is only safe here because we verified the arm is at rest.
if status.msg.ctrl_mode == robot.ARM_STATUS.CtrlMode.TEACHING_MODE:
    input("Arm is in TEACHING mode and at rest. Press Enter to reset it into program control (Ctrl+C to abort)... ")
    robot.reset()
    deadline = time.time() + 3
    while robot.get_arm_status().msg.ctrl_mode == robot.ARM_STATUS.CtrlMode.TEACHING_MODE:
        if time.time() > deadline:
            stop(robot, "Arm stayed in TEACHING mode after reset. Power-cycle the arm (at rest) and rerun.")
        time.sleep(0.1)
    print(f"Reset done. Control mode: {robot.get_arm_status().msg.ctrl_mode}")

input("The arm is about to ENABLE and make small slow moves. Clear the area, then press Enter (Ctrl+C to abort)... ")

try:
    deadline = time.time() + 5
    while not robot.enable():
        if time.time() > deadline:
            raise RuntimeError(f"Could not enable the arm. Status: {robot.get_arm_status()}")
        time.sleep(0.01)
    print("Enabled.")
    robot.set_speed_percent(SPEED_PERCENT)

    for name, target in WAYPOINTS:
        print(f"Moving: {name}")
        robot.move_j(target)
        reached, now = wait_until_reached(robot, target)
        if not reached:
            print(f"  Did NOT reach target. Stopping here, arm holds position.\n  target: {fmt(target)}\n  actual: {fmt(now)}")
            print(f"  status: {robot.get_arm_status()}")
            break
        print(f"  reached: {fmt(now)}")

    now = robot.get_joint_angles().msg
    if at_rest(now, 3.0):
        print("Arm is at the rest pose (verified).")
        if input("Disable motors now? [y/N] ").strip().lower() == "y":
            while not robot.disable():
                time.sleep(0.01)
            print("Disabled.")
    else:
        print(f"Arm is NOT at rest ({fmt(now)}). Leaving motors enabled so it does not drop.")
except KeyboardInterrupt:
    print("\nCtrl+C -> electronic emergency stop")
    robot.electronic_emergency_stop()
finally:
    robot.disconnect()
