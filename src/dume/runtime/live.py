"""LampRuntime: runs the lamp live, with the sleep/wake behaviour on top of the learned controller.

Call control(t) once per control step (50 Hz), after placing the target (the user's head) and
before stepping the physics. While AWAKE the policy drives the joints (in 'awake' mood if the policy
has it); in every other state the sleep/wake animation drives them. The lamp brightness follows the
behaviour (dim while falling asleep, off when asleep, back up when waking).

Used by scripts/view_live.py (interactive) and scripts/record_sleep_demo.py (video).
"""
from __future__ import annotations

import numpy as np

from dume.behavior.sleep import Command, SleepController, State
from dume.sim.lamp import Brightness


class LampRuntime:
    def __init__(self, env, policy=None, controller: SleepController | None = None):
        self.env, self.policy = env, policy
        self.ctl = controller or SleepController()
        self.brightness = Brightness(env.m)
        self._last_user_ctrl = None
        if policy is not None and hasattr(env, "set_mood") and "awake" in env.moods:
            env.set_mood("awake")

    def reset(self, t: float = 0.0) -> None:
        self.ctl.reset(t, self.env.d.mocap_pos[0])
        self._last_user_ctrl = None

    def press(self, key: str) -> None:
        self.ctl.press(key)

    def control(self, t: float) -> Command:
        e, d = self.env, self.env.d
        q = d.qpos[e.qadr].copy()
        if self.policy is None and self.ctl.state == State.AWAKE:
            # manual mode: moving a joint slider counts as activity
            u = d.ctrl[e.act].copy()
            if self._last_user_ctrl is not None and np.abs(u - self._last_user_ctrl).max() > 1e-3:
                self.ctl.note_activity(t)
            self._last_user_ctrl = u
        cmd = self.ctl.update(t, q, d.mocap_pos[0])
        if cmd.policy:
            if self.policy is not None:
                action, _ = self.policy.predict(e.observe())
                e.prev_action = e.apply_action(action)
        else:
            d.ctrl[e.act] = cmd.q
            e.prev_action = np.zeros_like(e.prev_action)
            self._last_user_ctrl = d.ctrl[e.act].copy()
        d.ctrl[e.bright] = cmd.light
        self.brightness.apply(cmd.light)
        return cmd
