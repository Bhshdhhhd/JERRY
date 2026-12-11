"""Reward terms behave as specified."""
import numpy as np

from dume.envs.rewards.gaze import GazeRewardWeights, gaze_reward

W = GazeRewardWeights()
Z = np.zeros(5)


def test_perfect_tracking_scores_track_weight():
    r, t = gaze_reward(0.0, Z, Z, 0.0, 0.0, False, 0, W)
    assert np.isclose(r, W.track) and np.isclose(t["track"], W.track)


def test_tracking_term_decreases_with_error():
    vals = [gaze_reward(th, Z, Z, 0, 0, False, 0, W)[1]["track"] for th in (0.0, 0.1, 0.3, 1.0)]
    assert all(a > b for a, b in zip(vals, vals[1:]))


def test_penalties_are_negative():
    _, t = gaze_reward(0.0, np.ones(5), -np.ones(5), 5.0, 2.0, True, 2, W)
    for k in ("smooth", "energy", "base", "collision", "limit"):
        assert t[k] < 0
