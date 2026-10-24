"""Rotations, polygons and offline Piper kinematics (IK built on the SDK's own fk(), no CAN I/O)."""
import math
import random

import numpy as np

# ---------------------------------------------------------------- rotations (SDK: ZYX roll/pitch/yaw)


def rpy_to_R(roll, pitch, yaw):
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def R_to_rpy(R):
    pitch = math.asin(max(-1.0, min(1.0, -R[2, 0])))
    if abs(math.cos(pitch)) > 1e-9:
        roll = math.atan2(R[2, 1], R[2, 2])
        yaw = math.atan2(R[1, 0], R[0, 0])
    else:  # gimbal lock: put everything into yaw
        roll = 0.0
        yaw = math.atan2(-R[0, 1], R[1, 1])
    return [roll, pitch, yaw]


def Rz(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def axis_angle_R(axis, angle):
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    K = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    return np.eye(3) + math.sin(angle) * K + (1.0 - math.cos(angle)) * K @ K


def pose_to_T(pose):
    T = np.eye(4)
    T[:3, :3] = rpy_to_R(*pose[3:])
    T[:3, 3] = pose[:3]
    return T


def T_to_pose(T):
    return [float(v) for v in T[:3, 3]] + R_to_rpy(T[:3, :3])


def rotvec(R):
    """Axis-angle vector of rotation matrix R."""
    angle = math.acos(max(-1.0, min(1.0, (np.trace(R) - 1.0) / 2.0)))
    if angle < 1e-9:
        return np.zeros(3)
    if abs(angle - math.pi) < 1e-6:
        # 180 deg: axis from the largest diagonal element
        i = int(np.argmax(np.diag(R)))
        axis = np.sqrt(max(0.0, (R[i, i] + 1.0) / 2.0)) * np.eye(3)[i]
        for j in range(3):
            if j != i:
                axis[j] = R[i, j] / (2.0 * axis[i])
        return angle * axis / np.linalg.norm(axis)
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2.0 * math.sin(angle))
    return angle * axis


def wrap_pi(angle):
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def wrap_half_pi(angle):
    """Wrap an undirected axis angle into [-pi/2, pi/2)."""
    return (angle + math.pi / 2.0) % math.pi - math.pi / 2.0


# ---------------------------------------------------------------- polygons (lists of [x, y])


def point_in_polygon(x, y, polygon):
    inside = False
    n = len(polygon)
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            if x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
                inside = not inside
    return inside


def polygon_centroid(polygon):
    pts = np.asarray(polygon, dtype=float)
    x, y = pts[:, 0], pts[:, 1]
    x2, y2 = np.roll(x, -1), np.roll(y, -1)
    cross = x * y2 - x2 * y
    area = cross.sum() / 2.0
    if abs(area) < 1e-12:
        return float(x.mean()), float(y.mean())
    return float(((x + x2) * cross).sum() / (6 * area)), float(((y + y2) * cross).sum() / (6 * area))


def distance_to_polygon(x, y, polygon):
    """0 inside, else distance to the nearest edge."""
    if point_in_polygon(x, y, polygon):
        return 0.0
    best = math.inf
    n = len(polygon)
    for i in range(n):
        ax, ay = polygon[i]
        bx, by = polygon[(i + 1) % n]
        dx, dy = bx - ax, by - ay
        length2 = dx * dx + dy * dy
        t = 0.0 if length2 == 0 else max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / length2))
        best = min(best, math.hypot(x - (ax + t * dx), y - (ay + t * dy)))
    return best


def rect_polygon(cx, cy, length, width, yaw):
    """Corners of a length x width rectangle centred at (cx, cy), long axis at angle yaw."""
    u = np.array([math.cos(yaw), math.sin(yaw)])
    v = np.array([-math.sin(yaw), math.cos(yaw)])
    c = np.array([cx, cy])
    return [list(map(float, c + su * length / 2 * u + sv * width / 2 * v))
            for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1))]


# ---------------------------------------------------------------- kinematics


def piper_model():
    """(modified-DH table, joint limits) of the Piper, read from the SDK (same model as the controller)."""
    from pyAgxArm import ArmModel, create_agx_arm_config
    from pyAgxArm.api.constants import ROBOT_MDH_PRESET
    cfg = create_agx_arm_config(robot=ArmModel.PIPER, interface="agx_cando", channel="0")
    limits = [tuple(v) for v in cfg["joint_limits"].values()]
    return ROBOT_MDH_PRESET["piper"], limits


def _mdh_link(d, a, alpha, theta):
    """Modified DH: Rx(alpha) * Tx(a) * Rz(theta) * Tz(d) (as in pyAgxArm.utiles.mdh_kinematics)."""
    ca, sa = math.cos(alpha), math.sin(alpha)
    ct, st = math.cos(theta), math.sin(theta)
    return np.array([
        [ct, -st, 0.0, a],
        [ca * st, ca * ct, -sa, -sa * d],
        [sa * st, sa * ct, ca, ca * d],
        [0.0, 0.0, 0.0, 1.0],
    ])


class Kinematics:
    """TCP forward/inverse kinematics for the Piper + gripper.

    Forward kinematics uses the SDK's modified-DH table (same model as the controller; checked
    against robot.fk() in tests). IK is damped least squares with the analytic Jacobian, used to
    check that a target is reachable within joint limits before anything moves.
    """

    def __init__(self, tcp_offset_m, mdh=None, joint_limits=None, limit_margin_deg=1.0):
        if mdh is None or joint_limits is None:
            sdk_mdh, sdk_limits = piper_model()
            mdh = mdh or sdk_mdh
            joint_limits = joint_limits or sdk_limits
        self.mdh = [tuple(link) for link in mdh]
        margin = math.radians(limit_margin_deg)
        self.limits = [(lo + margin, hi - margin) for lo, hi in joint_limits]
        self.T_flange_tcp = np.eye(4)
        self.T_flange_tcp[2, 3] = tcp_offset_m

    def _frames(self, q):
        """Frame of every joint (its z axis is the joint axis) and the flange frame."""
        T = np.eye(4)
        frames = []
        for (d, a, alpha, offset), angle in zip(self.mdh, q):
            T = T @ _mdh_link(d, a, alpha, angle + offset)
            frames.append(T)
        return frames

    def flange_T(self, q):
        return self._frames(q)[-1]

    def tcp_T(self, q):
        return self.flange_T(q) @ self.T_flange_tcp

    def tcp_pose(self, q):
        return T_to_pose(self.tcp_T(q))

    def flange_pose(self, q):
        return T_to_pose(self.flange_T(q))

    def within_limits(self, q):
        return all(lo <= a <= hi for a, (lo, hi) in zip(q, self.limits))

    def _error_and_jacobian(self, q, T_target):
        frames = self._frames(q)
        T = frames[-1] @ self.T_flange_tcp
        p = T[:3, 3]
        J = np.zeros((6, 6))
        for i, F in enumerate(frames):
            z = F[:3, 2]
            J[:3, i] = np.cross(z, p - F[:3, 3])
            J[3:, i] = z
        e = np.concatenate([T_target[:3, 3] - p, rotvec(T_target[:3, :3] @ T[:3, :3].T)])
        return e, J

    # Gripper-down configurations found by sampling the SDK fk (radius m, height m, j2, j3, j5), j1 = 0.
    # Used only as starting guesses for the solver.
    TOPDOWN_SEEDS = (
        (0.15, 0.00, 1.28, -0.45, 0.88), (0.20, 0.00, 1.26, -0.32, 0.49), (0.25, 0.00, 1.43, -0.59, 0.63),
        (0.30, 0.00, 1.99, -1.27, 1.15), (0.35, 0.00, 1.96, -1.28, 1.12), (0.40, 0.00, 2.08, -1.31, 0.75),
        (0.45, 0.00, 2.29, -1.76, 1.10), (0.50, 0.00, 2.36, -1.86, 0.98), (0.55, 0.00, 2.61, -2.37, 1.18),
        (0.15, 0.15, 0.97, -0.71, 1.19), (0.20, 0.15, 1.24, -0.87, 1.18), (0.35, 0.15, 1.61, -1.33, 1.15),
        (0.40, 0.15, 1.82, -1.50, 1.13),
    )

    def ik(self, T_target, q_ref=None, max_iter=80, tol_m=5e-4, tol_rad=math.radians(0.5)):
        """Joint angles reaching T_target (TCP), or None. Prefers the solution closest to q_ref."""
        x, y, z = T_target[0, 3], T_target[1, 3], T_target[2, 3]
        r, base = math.hypot(x, y), math.atan2(y, x)
        candidates = [list(q_ref)] if q_ref is not None else []
        nearest = sorted(self.TOPDOWN_SEEDS, key=lambda s: abs(s[0] - r) + abs(s[1] - z))[:5]
        for _sr, _sz, j2, j3, j5 in nearest:
            candidates.append([base, j2, j3, 0.0, j5, 0.0])
        rng = random.Random(0)
        candidates += [[rng.uniform(lo, hi) for lo, hi in self.limits] for _ in range(2)]

        solutions = []
        for seed in candidates:
            q = self._solve(np.array(seed, dtype=float), T_target, max_iter, tol_m, tol_rad)
            if q is not None:
                solutions.append(q)
                if q_ref is None or len(solutions) >= 2:
                    break
        if not solutions:
            return None
        if q_ref is None:
            return solutions[0]
        return min(solutions, key=lambda s: float(np.abs(np.array(s) - np.array(q_ref)).sum()))

    def ik_down(self, x, y, z, yaw, R_down, q_ref=None, max_tilt_deg=0.0):
        """IK for the gripper pointing down at (x, y, z), turned by yaw about the vertical.

        - The two-finger gripper is symmetric, so yaw and yaw + 180 deg grip the same way; both are
          tried (J6 stops at +-170 deg).
        - J5 stops at +-70 deg, so a perfectly vertical gripper only reaches ~8 cm above the table.
          Higher up (lifting, travelling) the gripper may tilt its tip outward by up to
          max_tilt_deg; the smallest tilt that works is used.
        Returns (joints, yaw_used, tilt_deg) or (None, None, None).
        """
        tangent = np.cross([0.0, 0.0, 1.0], [x, y, 0.0])
        if np.linalg.norm(tangent) < 1e-9:
            tangent = np.array([0.0, 1.0, 0.0])
        tilts = [0.0] + [t for t in (10.0, 20.0, 30.0, 40.0) if t <= max_tilt_deg]
        for tilt in tilts:
            R_tilt = axis_angle_R(tangent, -math.radians(tilt))
            found = []
            for psi in (wrap_pi(yaw), wrap_pi(yaw + math.pi)):
                T = np.eye(4)
                T[:3, :3] = R_tilt @ Rz(psi) @ R_down
                T[:3, 3] = (x, y, z)
                q = self.ik(T, q_ref)
                if q is not None:
                    found.append((q, psi, tilt))
                    if q_ref is None:
                        break
            if found:
                if q_ref is None:
                    return found[0]
                return min(found, key=lambda s: float(np.abs(np.array(s[0]) - np.array(q_ref)).sum()))
        return None, None, None

    def _solve(self, q, T_target, max_iter, tol_m, tol_rad):
        lo = np.array([l for l, _ in self.limits])
        hi = np.array([h for _, h in self.limits])
        q = np.clip(q, lo, hi)
        damping = 0.03
        checkpoint = math.inf
        for it in range(max_iter):
            e, J = self._error_and_jacobian(q, T_target)
            err = np.linalg.norm(e[:3]) + 0.1 * np.linalg.norm(e[3:])
            if np.linalg.norm(e[:3]) < tol_m and np.linalg.norm(e[3:]) < tol_rad:
                return [float(a) for a in q]
            if it % 10 == 0:  # give up on seeds that stall (usually pinned at a joint limit)
                if err > 0.9 * checkpoint:
                    return None
                checkpoint = err
            step = J.T @ np.linalg.solve(J @ J.T + damping ** 2 * np.eye(6), e)
            norm = np.linalg.norm(step)
            if norm > 0.3:
                step *= 0.3 / norm
            q = np.clip(q + step, lo, hi)
        return None

    def min_tcp_z_on_path(self, q_from, q_to, samples=24):
        """Lowest TCP height along a straight joint-space move (approximates move_j's path)."""
        q_from, q_to = np.array(q_from), np.array(q_to)
        return min(self.tcp_T(q_from + (q_to - q_from) * t)[2, 3] for t in np.linspace(0.0, 1.0, samples))
