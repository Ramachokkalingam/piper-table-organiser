"""Read-only connection check. The arm does NOT move.

Prints firmware, arm status, joint angles and flange pose twice a second.
Press Ctrl+C to stop.
"""
import math
import time

from piper_connect import connect_piper, joint_problems

robot, fw = connect_piper()
print(f"Connected to Piper. Firmware: {fw['software_version']}  Hardware: {fw['hardware_version']}")

try:
    while True:
        status = robot.get_arm_status()
        joints = robot.get_joint_angles()
        pose = robot.get_flange_pose()
        if status is None or joints is None or pose is None:
            print("Waiting for data...")
            time.sleep(0.5)
            continue

        print("-" * 70)
        print(f"comm ok: {robot.is_ok()}   feedback rate: {robot.get_fps():.0f} Hz")
        print(f"status : {status.msg}")
        print(f"enabled: {robot.get_joints_enable_status_list()}")
        print("joints (deg): " + "  ".join(f"J{i + 1}={math.degrees(a):7.2f}" for i, a in enumerate(joints.msg)))
        x, y, z, roll, pitch, yaw = pose.msg
        print(
            f"flange : x={x:.3f} y={y:.3f} z={z:.3f} m   "
            f"roll={math.degrees(roll):.1f} pitch={math.degrees(pitch):.1f} yaw={math.degrees(yaw):.1f} deg"
        )
        for problem in joint_problems(robot):
            print(f"WARNING: {problem}")
        time.sleep(0.5)
except KeyboardInterrupt:
    pass
finally:
    robot.disconnect()
    print("Disconnected.")
