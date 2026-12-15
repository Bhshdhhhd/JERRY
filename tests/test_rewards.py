"""Reward terms behave as specified."""
import numpy as np

from jerry.envs.rewards.gaze import GazeRewardWeights, gaze_reward

W = GazeRewardWeights()
Z = np.zeros(5)


def test_perfect_tracking_scores_both_tracking_weights():
    r, t = gaze_reward(0.0, Z, Z, 0.0, 0.0, False, 0, W)
    assert np.isclose(r, W.track + W.coarse)


def test_coarse_term_rewards_improvement_far_from_target():
    far, nearer = (gaze_reward(th, Z, Z, 0, 0, False, 0, W)[1]["coarse"] for th in (3.0, 2.0))
    assert nearer > far


def test_penalty_scale_scales_penalties():
    args = (0.0, np.ones(5), -np.ones(5), 5.0, 2.0, False, 1, W)
    full, small = gaze_reward(*args, 1.0, 500.0, 1.0)[1], gaze_reward(*args, 0.1, 500.0, 1.0)[1]
    for k in ("smooth", "energy", "base", "arm", "limit"):
        assert np.isclose(small[k], 0.1 * full[k])


def test_tracking_term_decreases_with_error():
    vals = [gaze_reward(th, Z, Z, 0, 0, False, 0, W)[1]["track"] for th in (0.0, 0.1, 0.3, 1.0)]
    assert all(a > b for a, b in zip(vals, vals[1:]))


def test_penalties_are_negative():
    _, t = gaze_reward(0.0, np.ones(5), -np.ones(5), 5.0, 2.0, True, 2, W.__class__(accel=1e-4, arm=0.3), 1.0, 500.0, 1.0)
    for k in ("smooth", "energy", "accel", "base", "arm", "collision", "limit"):
        assert t[k] < 0
