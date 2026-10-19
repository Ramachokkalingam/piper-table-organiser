"""Shared helper: connect to the AgileX Piper arm through its USB-CAN adapter.

On Windows this uses the `agx_cando` python-can plugin (installed from
python-can-agx-cando/). The firmware version is read first so the SDK picks
the matching driver profile automatically.
"""
import math
import time
from platform import system

import can
from pyAgxArm import AgxArmFactory, ArmModel, create_agx_arm_config, resolve_firmware_profile


def can_backend(channel=None):
    """Return (interface, channel) for the current OS."""
    os_name = system()
    if os_name == "Windows":
        return "agx_cando", channel or "0"
    if os_name == "Linux":
        return "socketcan", channel or "can0"
    if os_name == "Darwin":
        return "slcan", channel or "/dev/ttyACM0"
    raise RuntimeError(f"Unsupported OS: {os_name}")


def connect_piper(robot_model=ArmModel.PIPER, channel=None, timeout=10.0, gripper=False):
    """Connect to the arm and return (robot, firmware_info).

    gripper=True also sets up the AgileX gripper (before connecting, as the SDK recommends)
    and makes it available as `robot.gripper`.
    """
    interface, channel = can_backend(channel)

    if interface == "agx_cando" and not can.detect_available_configs(interfaces=["agx_cando"]):
        raise RuntimeError(
            "No USB-CAN adapter found. Plug the arm's USB-CAN module into this PC "
            "(it shows up in Device Manager as 'candleLight USB to CAN adapter')."
        )

    # First connection with the default profile, only to read the firmware version.
    robot = AgxArmFactory.create_arm(
        create_agx_arm_config(robot=robot_model, interface=interface, channel=channel)
    )
    robot.connect()
    deadline = time.time() + timeout
    fw = robot.get_firmware()
    while fw is None:
        if time.time() > deadline:
            robot.disconnect()
            raise TimeoutError(
                "USB-CAN adapter found, but the arm is not answering. Check that the arm's "
                "24V power supply is on and the CAN cable is plugged into the arm."
            )
        print("Waiting for the arm to respond...")
        fw = robot.get_firmware()
    robot.disconnect()

    profile = resolve_firmware_profile(robot_model, fw["software_version"])
    robot = AgxArmFactory.create_arm(
        create_agx_arm_config(
            robot=robot_model, firmeware_version=profile, interface=interface, channel=channel
        )
    )
    if gripper:
        robot.gripper = robot.init_effector(robot.OPTIONS.EFFECTOR.AGX_GRIPPER)
    robot.connect()
    return robot, fw


DRIVER_FAULT_FLAGS = (
    "voltage_too_low", "motor_overheating", "driver_overcurrent",
    "driver_overheating", "collision_status", "driver_error_status", "stall_status",
)


def joint_problems(robot, robot_model=ArmModel.PIPER, margin_deg=3.0):
    """Return a list of reasons it is unsafe to command motion (empty list = OK)."""
    joints = robot.get_joint_angles()
    status = robot.get_arm_status()
    if joints is None or status is None:
        return ["No feedback from the arm yet."]

    problems = []
    limits = create_agx_arm_config(robot=robot_model)["joint_limits"]
    margin = math.radians(margin_deg)
    for i, (lo, hi) in enumerate(limits.values()):
        angle = joints.msg[i]
        if not lo - margin <= angle <= hi + margin:
            problems.append(
                f"J{i + 1} reads {math.degrees(angle):.1f} deg, outside its range "
                f"{math.degrees(lo):.0f}..{math.degrees(hi):.0f} deg (reading is not trustworthy)."
            )

    err = status.msg.err_status
    for i in range(1, 7):
        if getattr(err, f"joint_{i}_angle_limit"):
            problems.append(f"J{i} angle limit error.")
        if getattr(err, f"communication_status_joint_{i}"):
            problems.append(f"J{i} communication error.")
        driver = robot.get_driver_states(i)
        if driver is not None:
            for flag in DRIVER_FAULT_FLAGS:
                if getattr(driver.msg.foc_status, flag):
                    problems.append(f"J{i} driver fault: {flag}.")
    return problems


def wait_until_reached(robot, target, tol_deg=2.0, timeout=20.0, should_stop=None):
    """Wait until every joint is within tol_deg of target. Returns (reached, last_joint_angles).

    should_stop: optional callable; when it returns True the wait ends early with reached=False.
    """
    tol = math.radians(tol_deg)
    start = time.monotonic()
    joints = None
    while time.monotonic() - start < timeout:
        if should_stop is not None and should_stop():
            break
        feedback = robot.get_joint_angles()
        if feedback is not None:
            joints = feedback.msg
            if all(abs(a - t) <= tol for a, t in zip(joints, target)):
                return True, joints
        time.sleep(0.05)
    return False, joints


def _rpy_matrix(roll, pitch, yaw):
    """Rotation matrix (nested lists) for the SDK's ZYX roll/pitch/yaw convention."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ]


def pose_error(pose_a, pose_b):
    """(position error in mm, orientation error in deg) between two [x,y,z,roll,pitch,yaw] poses."""
    pos_mm = 1000.0 * math.dist(pose_a[:3], pose_b[:3])
    ra, rb = _rpy_matrix(*pose_a[3:]), _rpy_matrix(*pose_b[3:])
    trace = sum(ra[i][k] * rb[i][k] for i in range(3) for k in range(3))  # trace(Ra^T Rb)
    angle = math.degrees(math.acos(max(-1.0, min(1.0, (trace - 1.0) / 2.0))))
    return pos_mm, angle


def wait_until_pose_reached(robot, tcp_target, tol_mm=5.0, tol_deg=3.0, timeout=20.0, should_stop=None):
    """Wait until the measured TCP pose (get_tcp_pose) is within tolerance of tcp_target.

    Returns (reached, last_tcp_pose). Compares measured state, never a status flag.
    """
    start = time.monotonic()
    pose = None
    while time.monotonic() - start < timeout:
        if should_stop is not None and should_stop():
            break
        feedback = robot.get_tcp_pose()
        if feedback is not None:
            pose = feedback.msg
            pos_mm, ang_deg = pose_error(pose, tcp_target)
            if pos_mm <= tol_mm and ang_deg <= tol_deg:
                return True, pose
        time.sleep(0.05)
    return False, pose


REST_TOL_DEG = 5.0


def at_rest(joints, tol_deg=REST_TOL_DEG):
    """True when every joint angle (radians) is within tol_deg of 0 (the folded rest pose)."""
    return all(abs(math.degrees(a)) <= tol_deg for a in joints)


def preflight_problems(robot, rest_tol_deg=REST_TOL_DEG):
    """Every reason it is unsafe to enable the arm and start moving (empty list = OK).

    Same gates as first_move.py: readings in range, no joint/driver faults, status NORMAL,
    and the arm folded at the rest pose.
    """
    problems = joint_problems(robot)
    status = robot.get_arm_status()
    joints = robot.get_joint_angles()
    if status is None or joints is None:
        return problems or ["No feedback from the arm yet."]
    if status.msg.arm_status != robot.ARM_STATUS.ArmStatus.NORMAL:
        problems.append(f"Arm status is {status.msg.arm_status}, not NORMAL.")
    if not at_rest(joints.msg, rest_tol_deg):
        problems.append(
            f"Arm is not at the rest pose (all joints within {rest_tol_deg:.0f} deg of 0). "
            "Power the arm off, fold it to rest by hand while supporting it, power it on and retry."
        )
    return problems


def in_teach_mode(robot):
    status = robot.get_arm_status()
    return status is not None and status.msg.ctrl_mode == robot.ARM_STATUS.CtrlMode.TEACHING_MODE


def leave_teach_mode(robot, timeout=3.0):
    """Reset the arm out of teaching mode so it accepts program commands.

    reset() cuts motor power, so this refuses unless preflight_problems() is empty (arm at rest).
    Returns True when the arm left teaching mode.
    """
    problems = preflight_problems(robot)
    if problems:
        raise RuntimeError("Refusing to reset: " + "; ".join(problems))
    robot.reset()
    deadline = time.time() + timeout
    while in_teach_mode(robot):
        if time.time() > deadline:
            return False
        time.sleep(0.1)
    return True
