"""LampRuntime: sliders wake the lamp, and moods can come from two different trained policies."""
import numpy as np
import pytest

from jerry import REPO_ROOT
from jerry.behavior.sleep import State
from jerry.envs.gaze_env import JerryGazeEnv
from jerry.runtime.live import LampRuntime

L1 = REPO_ROOT / "models" / "layer1_gaze"
L2 = REPO_ROOT / "models" / "layer2_moods"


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
    env = JerryGazeEnv(); start(env)
    rt = LampRuntime(env); rt.reset(env.d.time)
    rt.press("sleep"); step(rt, env, 150)                # 3 s into falling asleep
    assert rt.ctl.state == State.FALLING_ASLEEP
    env.d.ctrl[env.act[2]] += 0.2                        # the user drags the elbow slider
    assert step(rt, env).state == State.WAKING_FAST


def test_brightness_slider_wakes_it_from_sleep():
    env = JerryGazeEnv(); start(env)
    rt = LampRuntime(env); rt.reset(env.d.time)
    rt.press("sleep"); step(rt, env, 520)
    assert rt.ctl.state == State.ASLEEP
    env.d.ctrl[env.bright] = 0.6
    assert step(rt, env).state == State.WAKING_SLOW



def test_layer1_awake_plus_curious_and_sleepy_from_layer2():
    from jerry.envs.mood_env import JerryMoodEnv
    from jerry.utils.config import load_config
    from jerry.utils.policy import TrainedPolicy
    env = JerryGazeEnv(**load_config(L1 / "config.yaml")["env"].get("kwargs", {})); start(env)
    rt = LampRuntime(env, TrainedPolicy(L1))
    env2 = JerryMoodEnv(**load_config(L2 / "config.yaml")["env"].get("kwargs", {}))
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


def test_pausing_tracking_stops_the_policy_and_resuming_restarts_it():
    from jerry.sim.sensors import target_path
    from jerry.utils.config import load_config
    from jerry.utils.policy import TrainedPolicy
    env = JerryGazeEnv(**load_config(L1 / "config.yaml")["env"].get("kwargs", {})); start(env)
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


def test_jacobian_baseline_runs_in_the_live_runtime():
    from jerry.controllers.jacobian import JacobianTracker
    from jerry.sim.lamp import gaze_error
    env = JerryGazeEnv(); start(env)
    env.d.mocap_pos[0] = [0.55, 0.15, 0.40]
    rt = LampRuntime(env, JacobianTracker(env)); rt.reset(env.d.time)
    step(rt, env, 100)
    assert np.degrees(gaze_error(env.d, env.d.mocap_pos[0])) < 5


def test_released_models_load_and_old_env_ids_still_work():
    import gymnasium as gym
    from jerry.utils.config import load_config
    from jerry.utils.policy import TrainedPolicy
    for d, n_obs in ((L1, 23), (L2, 28)):
        cfg = load_config(d / "config.yaml")["env"]
        assert cfg["id"].startswith("Jerry")
        env = gym.make(cfg["id"], **cfg.get("kwargs", {}))
        obs, _ = env.reset(seed=0)
        assert obs.shape == (n_obs,)
        action, _ = TrainedPolicy(d).predict(obs)
        assert action.shape == (5,)
    assert gym.make("DumeGaze-v0").unwrapped.__class__.__name__ == "JerryGazeEnv"
