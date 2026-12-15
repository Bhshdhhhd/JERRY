"""LampRuntime: runs the lamp live, with the sleep/wake behaviour on top of the learned controller(s).

Call control(t) once per control step (50 Hz), after placing the target (the user's head) and
before stepping the physics. While AWAKE a policy drives the joints, picked by the current mood;
in every other state the sleep/wake/scan animation drives them. The lamp brightness follows the
behaviour (dim while falling asleep, off when asleep, back up when waking).

Moods from several policies. The main policy covers its own moods (a Layer 1 gaze policy has no
moods and counts as "awake"). add_mood_policy() adds the moods of another run that the main policy
does not have, e.g. Layer 1 run 3 for "awake" plus curious and sleepy from Layer 2 run 4. All
policies drive the same simulation; only the active one is queried.

Touching a control (a joint slider, the brightness slider, or the mood) counts as activity, and wakes
the lamp if it is falling asleep or asleep.

Used by scripts/demo/view_live.py (interactive), scripts/record/record_sleep_demo.py (video) and
scripts/demo/run_scan.py (scan + workspace map).
"""
from __future__ import annotations

import numpy as np

from jerry.behavior.sleep import Command, SleepController, State
from jerry.sim.lamp import Brightness


class LampRuntime:
    def __init__(self, env, policy=None, controller: SleepController | None = None):
        self.env, self.policy = env, policy
        self.ctl = controller or SleepController()
        self.brightness = Brightness(env.m)
        self._written = None              # control values this runtime wrote last step
        self.tracking = True              # False: the policy is paused; the lamp holds still and the
                                          # joint sliders drive it (sleep/wake/scan still work)
        self.routes = {}                  # mood -> (env, policy)
        if policy is not None:
            for mood in (env.moods if hasattr(env, "set_mood") else ("awake",)):
                self.routes[mood] = (env, policy)
        self.mood = "awake" if "awake" in self.routes or policy is None else next(iter(self.routes))
        self.set_mood(self.mood)

    # ------------------------------------------------------------------ moods
    def add_mood_policy(self, env2, policy2) -> list[str]:
        """Add the moods of another policy (its env must be built for the same model) that the main
        policy lacks. env2 is attached to the main simulation. Returns the moods added."""
        env2.m, env2.d = self.env.m, self.env.d
        added = [mood for mood in env2.moods if mood not in self.routes]
        for mood in added:
            self.routes[mood] = (env2, policy2)
        return added

    @property
    def moods(self) -> list[str]:
        return list(self.routes)

    def set_mood(self, mood: str) -> None:
        if self.routes and mood not in self.routes:
            raise ValueError(f"no policy for mood {mood!r}; available: {self.moods}")
        env, _ = self.routes.get(mood, (self.env, None))
        if hasattr(env, "set_mood") and mood in getattr(env, "moods", ()):
            env.set_mood(mood)
        if mood != self.mood:
            env.prev_action = np.zeros_like(env.prev_action)
        self.mood = mood

    # ------------------------------------------------------------------ inputs
    def reset(self, t: float = 0.0) -> None:
        self.ctl.reset(t, self.env.d.mocap_pos[0])
        self._written = None

    def press(self, key: str) -> None:
        self.ctl.press(key)

    def _controls(self):
        e = self.env
        return np.append(e.d.ctrl[e.act], e.d.ctrl[e.bright])

    def control(self, t: float) -> Command:
        e, d = self.env, self.env.d
        # Did the user move a slider since our last write? That is activity, and it wakes the lamp.
        u = self._controls()
        if self._written is not None and np.abs(u - self._written).max() > 1e-3:
            self.ctl.note_activity(t, wake=True)
        q = d.qpos[e.qadr].copy()
        cmd = self.ctl.update(t, q, d.mocap_pos[0])
        if self.ctl.scan_finished:
            # J1 is continuous: after the full turn, wrap it back to (-pi, pi] (same physical pose)
            turns = np.round(d.qpos[e.qadr[0]] / (2 * np.pi))
            d.qpos[e.qadr[0]] -= 2 * np.pi * turns
            cmd.q[0] -= 2 * np.pi * turns
        if cmd.policy:
            env, policy = self.routes.get(self.mood, (e, None))
            if policy is not None and self.tracking:
                env._target_vel = e._target_vel
                action, _ = policy.predict(env.observe())
                env.prev_action = env.apply_action(action)
        else:
            d.ctrl[e.act] = cmd.q
            for env, _ in set(self.routes.values()) | {(e, None)}:
                env.prev_action = np.zeros_like(env.prev_action)
        d.ctrl[e.bright] = cmd.light
        self.brightness.apply(cmd.light)
        self._written = self._controls()
        return cmd
