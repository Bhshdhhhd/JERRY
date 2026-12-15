"""Layer 2: JerryMoodEnv API, mood conditioning and style rewards."""
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from jerry.envs.mood_env import JerryMoodEnv
from jerry.envs.rewards.style import MOODS, style_reward, MOOD_DEFAULTS
from jerry.sim.lamp import MAX_SPEED


@pytest.fixture
def env():
    e = JerryMoodEnv(moods=MOODS)
    yield e
    e.close()


def test_gymnasium_api(env):
    check_env(env, skip_render_check=True)


@pytest.mark.parametrize("mood", MOODS)
def test_mood_sets_onehot_speed_and_filter(env, mood):
    obs, info = env.reset(seed=0, options={"mood": mood})
    assert info["mood"] == mood
    assert obs.shape == (28,) and obs[23 + MOODS.index(mood)] == 1.0 and obs[23:].sum() == 1.0
    spec = MOOD_DEFAULTS[mood]
    np.testing.assert_allclose(env.speed_limit, MAX_SPEED * spec.speed_scale)
    assert env.action_filter == spec.action_filter


def test_random_mood_only_from_enabled_list():
    e = JerryMoodEnv(moods=("curious", "sleepy"))
    seen = {e.reset(seed=s)[1]["mood"] for s in range(30)}
    assert seen == {"curious", "sleepy"}


def test_step_adds_style_terms(env):
    env.reset(seed=0, options={"mood": "curious"})
    *_, info = env.step(np.zeros(5))
    assert "s_near" in info and "s_high" in info


def test_style_terms_point_the_right_way():
    p = {m: MOOD_DEFAULTS[m].style for m in MOODS}
    kw = dict(theta=0.0, head_speed=0.0)
    at_pose = style_reward("awake", p["awake"], eye_dist=0.5, eye_height=0.3, q=[0, -0.475, 1.4, 0.9, 0], **kw)["pose"]
    off_pose = style_reward("awake", p["awake"], eye_dist=0.5, eye_height=0.3, q=[0, 0.2, 2.2, 0.9, 0], **kw)["pose"]
    assert at_pose > off_pose
    near = style_reward("curious", p["curious"], eye_dist=0.30, eye_height=0.3, **kw)["near"]
    far = style_reward("curious", p["curious"], eye_dist=0.80, eye_height=0.3, **kw)["near"]
    assert near > far
    low = style_reward("sleepy", p["sleepy"], eye_dist=0.5, eye_height=0.12, **kw)["low"]
    high = style_reward("sleepy", p["sleepy"], eye_dist=0.5, eye_height=0.40, **kw)["low"]
    assert low > high > 0          # dense: still some signal at the normal head height
    calm = style_reward("excited", p["excited"], eye_dist=0.5, eye_height=0.3, theta=0.0, head_speed=0.1)["lively"]
    lively = style_reward("excited", p["excited"], eye_dist=0.5, eye_height=0.3, theta=0.0, head_speed=2.0)["lively"]
    assert lively > calm
    on_you = style_reward("shy", p["shy"], eye_dist=0.5, eye_height=0.3, theta=0.0, head_speed=0)["glance_past"]
    past_you = style_reward("shy", p["shy"], eye_dist=0.5, eye_height=0.3, theta=np.radians(20), head_speed=0)["glance_past"]
    assert past_you > on_you


def test_legacy_vocab_keeps_old_policies_loadable():
    e = JerryMoodEnv(moods=("curious", "sleepy"), mood_vocab=("curious", "shy", "excited", "sleepy"))
    obs, _ = e.reset(seed=0, options={"mood": "sleepy"})
    assert obs.shape == (27,) and obs[23 + 3] == 1.0
    e.close()
