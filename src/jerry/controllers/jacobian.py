"""Jacobian baseline for Layer 1: a resolved-rate (Jacobian) look-at controller, no learning.

Standard non-learned approach. Each control step:
  1. theta = angle between the gaze axis f and the direction to the target u;
     the desired gaze rotation is omega = k * theta * (f x u)/|f x u|.
  2. Only rotation that moves the gaze axis matters (not roll about it), so omega and the
     gaze site's rotational Jacobian are projected onto the two axes perpendicular to f.
  3. Weighted damped least squares solves for joint speeds of J1 (base), J4 (pitch), J5 (pan);
     the base has a higher weight (cost), so the head leads and the body follows.
     J2 and J3 hold their pose.
It outputs the same normalised actions as the policy, so it obeys the same motor speed limits.
"""
from __future__ import annotations

import mujoco
import numpy as np

from jerry.sim.lamp import MAX_SPEED

USED = [0, 3, 4]          # joint indices: J1 base yaw, J4 head pitch, J5 head pan


class JacobianTracker:
    def __init__(self, env, k: float = 5.0, base_weight: float = 4.0, damping: float = 0.05):
        self.env = env.unwrapped if hasattr(env, "unwrapped") else env
        self.k, self.damping = k, damping
        self.w_inv = np.diag([1 / base_weight, 1.0, 1.0])
        self.site = self.env.m.site("gaze").id
        self.jacr = np.zeros((3, self.env.m.nv))

    def predict(self, obs=None, deterministic=True):
        e = self.env
        m, d = e.m, e.d
        R = d.site_xmat[self.site].reshape(3, 3)
        f = R[:, 2]
        v = d.mocap_pos[0] - d.site_xpos[self.site]
        u = v / (np.linalg.norm(v) + 1e-9)
        axis = np.cross(f, u)
        s = np.linalg.norm(axis)
        theta = np.arctan2(s, f @ u)
        omega = self.k * theta * (axis / s if s > 1e-9 else np.zeros(3))

        mujoco.mj_jacSite(m, d, None, self.jacr, self.site)
        P = R[:, :2].T                                   # project onto (down, left) axes
        J = P @ self.jacr[:, e.vadr[USED]]               # 2 x 3
        w = P @ omega
        JW = J @ self.w_inv
        dq = self.w_inv @ J.T @ np.linalg.solve(JW @ J.T + self.damping ** 2 * np.eye(2), w)

        action = np.zeros(5)
        action[USED] = dq / MAX_SPEED[USED]              # rad/s -> fraction of motor speed
        return np.clip(action, -1, 1), None


# Name used before the project was reorganised.
ScriptedTracker = JacobianTracker
