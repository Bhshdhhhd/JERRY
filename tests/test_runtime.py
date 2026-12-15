"""LampRuntime: sliders wake the lamp, and moods can come from two different trained policies."""
import numpy as np
import pytest

from dume import REPO_ROOT
from dume.behavior.sleep import State
from dume.envs.gaze_env import DumeGazeEnv
from dume.runtime.live import LampRuntime

L1 = next(iter(sorted((REPO_ROOT / "runs").glob("layer1_run3_*"))), None)
L2 = next(iter(sorted((REPO_ROOT / "runs").glob("layer2_run4_*"))), None)


def start(env):
    env.reset(seed=0, options={"target_mode": "still"})
    key = env.m.key("active")
    env.d.qpos[:] = key.qpos
    env.d.ctrl[env.act] = key.qpos[env.qadr]
    env._target_vel = np.zeros(3)


def step(rt, env, n=1):
    for _ in range(n):
        cmd = rt.control(env.d.time)
        for _ in range(env.frame_skip):
            import mujoco
            mujoco.mj_step(env.m, env.d)
    return cmd


def test_moving_a_slider_wakes_the_lamp_while_falling_asleep():
    env = DumeGazeEnv(); start(env)
    rt = LampRuntime(env); rt.reset(env.d.time)
    rt.press("sleep"); step(rt, env, 150)                # 3 s into falling asleep
    assert rt.ctl.state == State.FALLING_ASLEEP
    env.d.ctrl[env.act[2]] += 0.2                        # the user drags the elbow slider
    assert step(rt, env).state == State.WAKING_FAST


def test_brightness_slider_wakes_it_from_sleep():
    env = DumeGazeEnv(); start(env)
    rt = LampRuntime(env); rt.reset(env.d.time)
    rt.press("sleep"); step(rt, env, 520)
    assert rt.ctl.state == State.ASLEEP
    env.d.ctrl[env.bright] = 0.6
    assert step(rt, env).state == State.WAKING_SLOW


@pytest.mark.skipif(L1 is None or L2 is None, reason="needs runs/layer1_run3_* and runs/layer2_run4_*")
def test_layer1_awake_plus_curious_and_sleepy_from_layer2():
    from dume.envs.mood_env import DumeMoodEnv
    from dume.utils.config import load_config
    from dume.utils.policy import TrainedPolicy
    env = DumeGazeEnv(**load_config(L1 / "config.yaml")["env"].get("kwargs", {})); start(env)
    rt = LampRuntime(env, TrainedPolicy(L1))
    env2 = DumeMoodEnv(**load_config(L2 / "config.yaml")["env"].get("kwargs", {}))
    env2.reset(seed=0)
    assert set(rt.add_mood_policy(env2, TrainedPolicy(L2))) == {"curious", "sleepy"}
    assert rt.routes["awake"][0] is env and rt.routes["curious"][0] is env2
    rt.reset(env.d.time)
    for mood in ("awake", "curious", "sleepy", "awake"):
        rt.set_mood(mood)
        before = env.d.ctrl[env.act].copy()
        step(rt, env, 25)
        assert not np.allclose(env.d.ctrl[env.act], before) or mood == "awake"
    assert env2.d is env.d                               # both policies drive one simulation
    with pytest.raises(ValueError):
        rt.set_mood("shy")


@pytest.mark.skipif(L1 is None, reason="needs runs/layer1_run3_*")
def test_pausing_tracking_stops_the_policy_and_resuming_restarts_it():
    from dume.sim.sensors import target_path
    from dume.utils.config import load_config
    from dume.utils.policy import TrainedPolicy
    env = DumeGazeEnv(**load_config(L1 / "config.yaml")["env"].get("kwargs", {})); start(env)
    rt = LampRuntime(env, TrainedPolicy(L1)); rt.reset(env.d.time)

    def follow(n):
        for _ in range(n):
            env.d.mocap_pos[0] = target_path(env.d.time)
            step(rt, env)

    follow(50)
    rt.tracking = False
    held = env.d.ctrl[env.act].copy()
    follow(100)                                          # the ball keeps moving
    np.testing.assert_allclose(env.d.ctrl[env.act], held)  # the lamp does not follow it
    assert rt.ctl.state == State.AWAKE
    rt.tracking = True
    follow(25)
    assert not np.allclose(env.d.ctrl[env.act], held)
