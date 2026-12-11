"""Layer 1 reward: track the target, move smoothly, save energy, let the head lead the body.

  r = w_track  * exp(-(theta / sigma)^2)      theta = gaze error (rad); sharp, rewards precision
    + w_coarse * (1 - theta / pi)              dense; rewards any improvement, even from far away
    - w_smooth * ||a_t - a_{t-1}||^2          jerky actions
    - w_energy * sum |tau * qdot|              mechanical power (W)
    - w_base   * |qdot_1|                      base yaw speed: turn the head first
    - w_collision * [any contact]
    - w_limit  * (number of joints within 5 deg of a limit)
The penalty terms are multiplied by `penalty_scale` (0-1), which a training curriculum ramps up
so the policy first discovers tracking, then learns to do it smoothly. Each term is returned
separately so it can be logged.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class GazeRewardWeights:
    track: float = 1.0
    sigma: float = 0.25
    coarse: float = 0.5
    smooth: float = 0.50
    energy: float = 0.05
    base: float = 0.05
    collision: float = 1.0
    limit: float = 0.05


def gaze_reward(theta, action, prev_action, power, base_speed, collision, n_near_limit,
                w: GazeRewardWeights, penalty_scale: float = 1.0) -> tuple[float, dict]:
    k = penalty_scale
    terms = {
        "track": w.track * float(np.exp(-(theta / w.sigma) ** 2)),
        "coarse": w.coarse * (1.0 - float(theta) / np.pi),
        "smooth": -k * w.smooth * float(np.sum((action - prev_action) ** 2)),
        "energy": -k * w.energy * float(power),
        "base": -k * w.base * abs(float(base_speed)),
        "collision": -w.collision * float(collision),
        "limit": -k * w.limit * float(n_near_limit),
    }
    return sum(terms.values()), terms
