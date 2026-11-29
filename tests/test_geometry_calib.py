import math

import numpy as np
import pytest

from organiser.calib import Calibration, detect_markers
from organiser.config import load_config
from organiser.geometry import Kinematics, R_to_rpy, Rz, pose_to_T, rpy_to_R
from organiser.layout import Layout
from organiser.sim import SimWorld, sim_calibration


@pytest.fixture(scope="module")
def kin():
    return Kinematics(0.1425)


def test_fk_matches_sdk(kin):
    from pyAgxArm import AgxArmFactory, ArmModel, create_agx_arm_config
    drv = AgxArmFactory.create_arm(create_agx_arm_config(robot=ArmModel.PIPER, interface="agx_cando", channel="0"))
    rng = np.random.default_rng(0)
    for _ in range(50):
        q = [rng.uniform(lo, hi) for lo, hi in kin.limits]
        assert np.allclose(pose_to_T(drv.fk(q)), kin.flange_T(q), atol=1e-9)


def test_rpy_roundtrip():
    for rpy in ([0.1, 0.2, 0.3], [math.pi, 0.0, 0.5], [-2.0, 1.2, -3.0]):
        R = rpy_to_R(*rpy)
        assert np.allclose(rpy_to_R(*R_to_rpy(R)), R)


def test_ik_down_reaches_target(kin):
    R_down = rpy_to_R(math.pi, 0.0, 0.0)
    q, yaw, tilt = kin.ik_down(0.30, 0.10, 0.02, 0.4, R_down)
    assert q is not None and tilt == 0.0
    T = kin.tcp_T(q)
    assert np.allclose(T[:3, 3], [0.30, 0.10, 0.02], atol=1e-3)
    assert T[2, 2] < -0.999  # gripper axis points straight down
    assert kin.within_limits(q)


def test_behind_the_arm_unreachable(kin):
    R_down = rpy_to_R(math.pi, 0.0, 0.0)
    q, _, _ = kin.ik_down(-0.30, 0.0, 0.02, 0.0, R_down)
    assert q is None  # J1 only turns +-150 deg


def test_calibration_roundtrip_and_parallax():
    calib = Calibration.synthetic()
    for x, y, h in ((0.3, 0.2, 0.0), (-0.2, 0.35, 0.03), (0.0, -0.4, 0.06)):
        u, v = calib.xy_to_pixel(x, y, h)
        assert np.allclose(calib.pixel_to_xy(u, v, h), (x, y), atol=1e-9)
    # a tall object's top appears further from the nadir than its footprint
    u0, v0 = calib.xy_to_pixel(0.4, 0.0, 0.0)
    u1, v1 = calib.xy_to_pixel(0.4, 0.0, 0.1)
    nu, nv = calib.xy_to_pixel(*calib.nadir)
    assert math.dist((u1, v1), (nu, nv)) > math.dist((u0, v0), (nu, nv))


def test_fit_recovers_homography():
    truth = Calibration.synthetic()
    xy = {0: (0.38, 0.14), 1: (0.38, -0.14), 2: (-0.2, 0.35), 3: (-0.2, -0.35), 4: (0.1, 0.3)}
    px = {k: truth.xy_to_pixel(*v) for k, v in xy.items()}
    fitted = Calibration.fit(px, xy, truth.image_size, 1.3)
    assert max(fitted.fit_errors_mm.values()) < 0.1
    assert np.allclose(fitted.pixel_to_xy(960, 540), truth.pixel_to_xy(960, 540), atol=1e-6)


def test_markers_found_in_sim_render_and_bump_check():
    cfg = load_config()
    layout = Layout(cfg)
    calib = sim_calibration(layout)
    seen = detect_markers(SimWorld(cfg, layout, calib).render())
    assert set(seen) == set(layout.markers)
    assert calib.check_markers(seen)[0] == "ok"
    shifted = {k: (u + 20, v) for k, (u, v) in seen.items()}
    assert calib.check_markers(shifted)[0] == "moved"
    assert calib.check_markers({0: seen[0]})[0] == "hidden"
