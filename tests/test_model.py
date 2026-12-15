"""The MJCF model compiles, has the expected structure, and every saved pose holds."""
import mujoco
import numpy as np
import pytest

from jerry.sim.lamp import JOINTS, MOTORS, load_model


@pytest.fixture(scope="module")
def model():
    return load_model()


def test_structure(model):
    m, _ = model
    assert [m.joint(i).name for i in range(m.njnt)] == list(JOINTS)
    assert all(m.actuator(a).id >= 0 for a in MOTORS)
    for cam in ("rgb_cam", "ir_cam", "side", "three_quarter"):
        assert m.camera(cam).id >= 0
    assert {m.key(i).name for i in range(m.nkey)} >= {"sketch", "home", "sleep"}


@pytest.mark.parametrize("key", ["sketch", "glance", "home", "sleep", "active", "asleep"])
def test_pose_holds_without_collision(model, key):
    m, d = model
    mujoco.mj_resetDataKeyframe(m, d, m.key(key).id)
    q0 = d.qpos.copy()
    for _ in range(1000):                       # 2 s
        mujoco.mj_step(m, d)
    assert np.isfinite(d.qpos).all()
    assert np.degrees(np.abs(d.qpos - q0)).max() < 2.0
    assert d.ncon == 0
