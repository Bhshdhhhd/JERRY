"""JerryGazeEnv follows the Gymnasium API and its observation/action conventions hold."""
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from jerry.envs.gaze_env import JerryGazeEnv
from jerry.controllers.jacobian import JacobianTracker
from jerry.sim.targets import MODES


@pytest.fixture
def env():
    e = JerryGazeEnv()
    yield e
    e.close()


def test_gymnasium_api(env):
    check_env(env, skip_render_check=True)


def test_reset_is_deterministic(env):
    a, _ = env.reset(seed=3)
    b, _ = env.reset(seed=3)
    np.testing.assert_allclose(a, b)


def test_episode_length(env):
    env.reset(seed=0)
    for t in range(env.max_steps):
        *_, term, trunc, _ = env.step(np.zeros(5))
        assert not term
    assert trunc and env.max_steps == 500


def test_action_respects_motor_speed(env):
    env.reset(seed=0)
    before = env.d.ctrl[env.act].copy()
    env.apply_action(np.ones(5))
    step = env.d.ctrl[env.act] - before
    from jerry.sim.lamp import MAX_SPEED
    assert np.all(step <= MAX_SPEED * env.dt + 1e-9)


@pytest.mark.parametrize("mode", MODES)
def test_baseline_tracks_each_mode(env, mode):
    ctl = JacobianTracker(env)
    obs, _ = env.reset(seed=1, options={"target_mode": mode})
    errs = []
    for _ in range(env.max_steps):
        a, _ = ctl.predict(obs)
        obs, r, _, _, info = env.step(a)
        errs.append(info["gaze_err_deg"])
    assert np.median(errs[100:]) < 10.0        # after 2 s the head is on target most of the time


def test_action_filter_blends_with_previous():
    e = JerryGazeEnv(action_filter=0.3)
    e.reset(seed=0)
    first = e.apply_action(np.ones(5))
    np.testing.assert_allclose(first, 0.7 * np.ones(5))        # previous applied action was 0
    e.prev_action = first
    second = e.apply_action(np.ones(5))
    np.testing.assert_allclose(second, 0.3 * 0.7 + 0.7)
    e.close()


def test_step_reports_arm_and_acceleration_penalties():
    e = JerryGazeEnv(reward={"accel": 1e-4, "arm": 0.3})
    e.reset(seed=0)
    *_, info = e.step(np.ones(5))
    assert info["r_accel"] < 0 and info["r_arm"] < 0
    e.close()
