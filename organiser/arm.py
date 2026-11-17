"""Arm backends with one interface: SafeArm (the real Piper) and FakeArm (no hardware).

Every move is checked against MEASURED state before the next one starts. Safety rules from the
2026-10-16 incident are enforced here, not left to callers:
- SafeArm refuses to enable unless preflight passes (readings sane, status NORMAL, folded at rest).
- reset()/disable() are only ever sent with the arm verified at rest.
- A stop request during motion triggers electronic_emergency_stop() (damped descent, no drop).
"""
import math
import threading
import time

import numpy as np

from .geometry import R_to_rpy, Rz, pose_to_T, rpy_to_R, wrap_pi

REST = [0.0] * 6


class ArmStopped(Exception):
    """Someone asked the arm to stop."""


class ArmFault(Exception):
    """The arm did not do what was asked (or refused to start). Needs a person to look."""


class ArmBase:
    def __init__(self, cfg, kin):
        a = cfg.section("arm")
        self.kin = kin
        self.dry_run = bool(a.get("dry_run", True))
        self.speed = int(a.get("speed_percent", 20))
        self.tcp_offset = float(a.get("tcp_offset_m", 0.1425))
        self.table_z = float(a.get("table_z", 0.0))
        self.force = float(a.get("gripper_force_n", 1.5))
        self.tol_mm = float(a.get("pose_tol_mm", 5.0))
        self.tol_deg = float(a.get("pose_tol_deg", 3.0))
        self.joint_tol = float(a.get("joint_tol_deg", 2.0))
        self.timeout = float(a.get("move_timeout_s", 20.0))
        self.R_down = rpy_to_R(*a.get("down_rpy", [math.pi, 0.0, 0.0]))
        # The fingers close along one flange axis; with R = Rz(yaw) @ R_down that direction is at
        # yaw + (angle of that axis in R_down) + finger_yaw_offset.
        self._finger_axis = {"x": 0, "y": 1}[a.get("finger_axis", "y")]
        self._finger_offset = math.radians(a.get("finger_yaw_offset_deg", 0.0))
        finger = self.R_down[:, self._finger_axis]
        self._closing_offset = math.atan2(finger[1], finger[0]) + self._finger_offset
        self._stop = threading.Event()
        self.moving = False
        self.estopped = False
        self.status = "not started"

    # ------------------------------------------------------------- gripper direction

    def yaw_for_closing(self, closing_angle):
        """Yaw (about vertical, applied to the down orientation) that makes the fingers close along closing_angle."""
        return wrap_pi(closing_angle - self._closing_offset)

    def closing_angle_of(self, q):
        """Direction the fingers close along (rad, about vertical) at joint angles q."""
        finger = self.kin.tcp_T(q)[:3, self._finger_axis]
        return math.atan2(finger[1], finger[0]) + self._finger_offset

    def down_pose(self, x, y, z, yaw):
        """TCP pose [x, y, z, roll, pitch, yaw] for the vertical gripper turned by yaw."""
        return [x, y, z] + R_to_rpy(Rz(yaw) @ self.R_down)

    # ------------------------------------------------------------- stop handling

    def request_stop(self):
        self._stop.set()
        if self.moving and not self.estopped:
            self._emergency_stop()

    def clear_stop(self):
        self._stop.clear()

    @property
    def stop_requested(self):
        return self._stop.is_set()

    def check_stop(self):
        if self._stop.is_set():
            raise ArmStopped()

    # ------------------------------------------------------------- guarded moves

    def _check_target(self, tcp_T, label):
        z = tcp_T[2, 3]
        if z < self.table_z + 0.005:
            raise ArmFault(f"{label}: target {1000 * (z - self.table_z):.0f} mm above the table is too low")
        if self.dry_run and z < self.table_z + 0.05:
            raise ArmFault(f"{label}: dry run never goes below 5 cm above the table")

    def move_joints(self, q, label="move"):
        self.check_stop()
        if list(q) != REST:  # rest is the folded pose on the J2/J3 end stops, inside the hardware limits
            if not self.kin.within_limits(q):
                raise ArmFault(f"{label}: joint target outside the limits")
            self._check_target(self.kin.tcp_T(q), label)
        self.status = label
        self.moving = True
        try:
            self._move_j(list(map(float, q)), label)
        finally:
            self.moving = False
        self.check_stop()

    def move_linear(self, tcp_pose, label="move"):
        self.check_stop()
        self._check_target(pose_to_T(tcp_pose), label)
        self.status = label
        self.moving = True
        try:
            self._move_l(list(map(float, tcp_pose)), label)
        finally:
            self.moving = False
        self.check_stop()

    def gripper(self, width, label="gripper"):
        """Open/close to width (m); returns the measured width once it stops moving."""
        self.check_stop()
        if self.dry_run:
            return width
        self.status = label
        return self._gripper(max(0.0, min(0.07, width)), self.force)

    def tcp_xy(self):
        T = self.kin.tcp_T(self.joints())
        return float(T[0, 3]), float(T[1, 3])

    def at_rest(self, tol_deg=3.0):
        return all(abs(math.degrees(a)) <= tol_deg for a in self.joints())

    # ------------------------------------------------------------- backend-specific

    def start(self, confirm=input):
        raise NotImplementedError

    def joints(self):
        raise NotImplementedError

    def _move_j(self, q, label):
        raise NotImplementedError

    def _move_l(self, tcp_pose, label):
        raise NotImplementedError

    def _gripper(self, width, force):
        raise NotImplementedError

    def _emergency_stop(self):
        raise NotImplementedError

    def shutdown(self):
        pass


class FakeArm(ArmBase):
    """Pretends to be the arm: moves instantly (after a short delay), never touches hardware.

    With a SimWorld attached, closing the gripper over a simulated item picks it up.
    """

    def __init__(self, cfg, kin, sim=None, step_delay=0.35):
        super().__init__(cfg, kin)
        self.sim = sim
        self.step_delay = step_delay
        self.q = list(REST)
        self.width = 0.0
        self.log = []

    def start(self, confirm=input):
        self.status = "ready (simulated)"

    def joints(self):
        return list(self.q)

    def _sleep(self):
        end = time.time() + self.step_delay
        while time.time() < end:
            if self._stop.is_set():
                self.estopped = True
                raise ArmStopped()
            time.sleep(0.02)

    def _move_j(self, q, label):
        self.log.append(("move_j", label, q))
        self._sleep()
        self.q = list(q)

    def _move_l(self, tcp_pose, label):
        q = self.kin.ik(pose_to_T(tcp_pose), q_ref=self.q)
        if q is None:
            raise ArmFault(f"{label}: linear target not reachable")
        self.log.append(("move_l", label, tcp_pose))
        self._sleep()
        self.q = q

    def _gripper(self, width, force):
        self.log.append(("gripper", width))
        measured = width
        if self.sim is None and width < self.width:
            measured = max(width, 0.02)  # no simulator: pretend something was gripped
        elif self.sim is not None:
            T = self.kin.tcp_T(self.q)
            x, y, z = T[:3, 3]
            closing = self.closing_angle_of(self.q)
            if width < self.width:      # closing
                held = self.sim.grip(x, y, z - self.table_z, closing, self.width)
                measured = max(width, held)
            elif self.sim.held is not None:
                self.sim.release(x, y, closing)
        self.width = measured
        return measured

    def _emergency_stop(self):
        self.estopped = True
        self.log.append(("emergency_stop",))


class SafeArm(ArmBase):
    """The real Piper over USB-CAN (pyAgxArm)."""

    def __init__(self, cfg, kin):
        super().__init__(cfg, kin)
        self.robot = None
        self.grip = None

    def start(self, confirm=input):
        from piper_connect import connect_piper, in_teach_mode, leave_teach_mode, preflight_problems

        robot, fw = connect_piper(gripper=True)
        time.sleep(1.0)  # let all feedback arrive
        problems = preflight_problems(robot)
        if problems:
            robot.disconnect()
            raise ArmFault("NOT MOVING. Problems found:\n  - " + "\n  - ".join(problems))
        if in_teach_mode(robot):
            confirm("Arm is in TEACHING mode and at rest. Press Enter to reset it into program control (Ctrl+C to abort)... ")
            if not leave_teach_mode(robot):
                robot.disconnect()
                raise ArmFault("Arm stayed in TEACHING mode after reset. Power-cycle it (at rest) and retry.")
        deadline = time.time() + 5.0
        while not robot.enable():
            if time.time() > deadline:
                robot.disconnect()
                raise ArmFault(f"Could not enable the arm. Status: {robot.get_arm_status()}")
            time.sleep(0.01)
        robot.set_speed_percent(self.speed)
        robot.set_tcp_offset([0.0, 0.0, self.tcp_offset, 0.0, 0.0, 0.0])
        self.robot, self.grip = robot, robot.gripper
        self.status = f"ready (firmware {fw['software_version']}{', DRY RUN' if self.dry_run else ''})"

    def joints(self):
        feedback = self.robot.get_joint_angles()
        if feedback is None:
            raise ArmFault("no joint feedback")
        return list(feedback.msg)

    def _move_j(self, q, label):
        from piper_connect import wait_until_reached

        self.robot.move_j(q)
        reached, now = wait_until_reached(self.robot, q, self.joint_tol, self.timeout, self._stop.is_set)
        if self._stop.is_set():
            raise ArmStopped()
        if not reached:
            raise ArmFault(f"{label}: did not reach the joint target "
                           f"(target {np.degrees(q).round(1).tolist()}, now {np.degrees(now).round(1).tolist() if now else None})")

    def _move_l(self, tcp_pose, label):
        from piper_connect import wait_until_pose_reached

        self.robot.move_l(self.robot.get_tcp2flange_pose(tcp_pose))
        reached, now = wait_until_pose_reached(self.robot, tcp_pose, self.tol_mm, self.tol_deg,
                                               self.timeout, self._stop.is_set)
        if self._stop.is_set():
            raise ArmStopped()
        if not reached:
            raise ArmFault(f"{label}: did not reach the gripper pose (target {np.round(tcp_pose, 3).tolist()}, "
                           f"now {np.round(now, 3).tolist() if now else None})")

    def _gripper(self, width, force):
        self.grip.move_gripper_m(value=width, force=force)
        start = time.time()
        last, still_since = None, time.time()
        while time.time() - start < 3.0:
            if self._stop.is_set():
                raise ArmStopped()
            status = self.grip.get_gripper_status()
            if status is not None:
                value = float(status.msg.value)
                if abs(value - width) < 0.002:
                    return value
                if last is not None and abs(value - last) > 0.0005:
                    still_since = time.time()
                elif time.time() - still_since > 0.4 and time.time() - start > 0.5:
                    return value  # stopped on an object
                last = value
            time.sleep(0.05)
        if last is None:
            raise ArmFault("no gripper feedback")
        return last

    def _emergency_stop(self):
        self.robot.electronic_emergency_stop()
        self.estopped = True

    def shutdown(self):
        if self.robot is None:
            return
        try:
            if not self.estopped and self.at_rest(3.0):
                deadline = time.time() + 3.0
                while not self.robot.disable() and time.time() < deadline:
                    time.sleep(0.01)
                print("Arm at rest (verified); motors disabled.")
            else:
                print("Arm is NOT verified at rest: leaving motors as they are so it does not drop.")
        finally:
            self.robot.disconnect()
