"""Sleep and wake behaviour for DUMe: keyframed animations and the state machine that runs them.

States
  AWAKE           the RL policy (or the user, in manual mode) drives the lamp
  FALLING_ASLEEP  3.0 s: head droops, nods twice, arm folds down, settles; light fades to dim
  ASLEEP          holds the rest pose (POSE_ASLEEP); light off
  WAKING_SLOW     5.0 s: head lifts, looks left and right, arm rises to POSE_ACTIVE; light fades up
  WAKING_FAST     0.7 s: straight back to POSE_ACTIVE; light back to full

Triggers
  sleep key (F8 in the viewer)        AWAKE or waking  -> FALLING_ASLEEP
  wake key  (F9)                      FALLING_ASLEEP   -> WAKING_FAST
                                      ASLEEP           -> WAKING_SLOW
  no activity for idle_seconds (10 s) AWAKE            -> FALLING_ASLEEP (automatic)
  the user moves (> move_threshold)   after an automatic sleep only:
                                      FALLING_ASLEEP   -> WAKING_FAST,  ASLEEP -> WAKING_SLOW
"Activity" means the target (the user's head) moved more than move_threshold (2 cm) or a key was pressed.
The base (J1) keeps the heading it had, so the lamp falls asleep facing where it was looking.

The poses were designed by the user with the viewer sliders (14 Dec 2026).
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np

# Joint order: J1 base yaw, J2 shoulder, J3 elbow, J4 head pitch, J5 head pan (rad)
POSE_ACTIVE = np.array([0.2, -0.475, 1.4, 0.916, 0.11])
POSE_ASLEEP = np.array([0.2, -1.17, 2.6, 0.627, 0.0])
J1, J2, J3, J4, J5 = range(5)
Q4_MIN = np.radians(6.0)          # stay inside the head-pitch range (model limit 5 deg)


def ease(u: float) -> float:
    """Smootherstep: starts and ends with zero speed and zero acceleration (no jerks at keyframes)."""
    u = min(max(u, 0.0), 1.0)
    return u * u * u * (u * (6 * u - 15) + 10)


@dataclass
class Keyframe:
    duration: float
    joints: dict            # joint index -> target angle, or a function of the previous keyframe's pose
    light: float | None = None


class Animation:
    """A sequence of keyframes, each eased from the previous pose. Built from the pose it starts at."""

    def __init__(self, name, start_q, start_light, keyframes):
        self.name = name
        self.segments = []
        q, light = np.array(start_q, float), float(start_light)
        for kf in keyframes:
            target = q.copy()
            for j, v in kf.joints.items():
                target[j] = v(q) if callable(v) else v
            target[J4] = max(target[J4], Q4_MIN)
            new_light = light if kf.light is None else kf.light
            self.segments.append((kf.duration, q, target, light, new_light))
            q, light = target, new_light
        self.duration = sum(s[0] for s in self.segments)
        self.end_q, self.end_light = q, light

    def sample(self, t: float):
        """Pose and light at time t (s) since the animation started."""
        for dur, q0, q1, l0, l1 in self.segments:
            if t < dur:
                u = ease(t / dur)
                return q0 + (q1 - q0) * u, l0 + (l1 - l0) * u
            t -= dur
        return self.end_q.copy(), self.end_light


def falling_asleep(q, light):
    """3.0 s. Head droops, nods twice (each nod smaller), then the arm folds down and it settles."""
    base = q[J1]
    return Animation("falling asleep", q, light, [
        Keyframe(0.70, {J4: lambda p: p[J4] - 0.50, J5: lambda p: p[J5] * 0.5}, light=0.70),   # head droops
        Keyframe(0.30, {J4: lambda p: p[J4] + 0.30}, light=0.60),                               # nod: catches itself
        Keyframe(0.35, {J4: lambda p: p[J4] - 0.35}, light=0.50),                               # droops again
        Keyframe(0.25, {J4: lambda p: p[J4] + 0.18}),                                           # smaller nod
        Keyframe(0.30, {J4: lambda p: p[J4] - 0.20, J5: 0.0}, light=0.35),                      # gives up
        Keyframe(0.90, {J1: base, J2: POSE_ASLEEP[J2], J3: POSE_ASLEEP[J3],                     # arm folds down
                        J4: POSE_ASLEEP[J4] - 0.06}, light=0.15),
        Keyframe(0.20, {J4: POSE_ASLEEP[J4]}, light=0.0),                                       # settles; light off
    ])


def waking_slow(q, light):
    """5.0 s. Head lifts, looks left and right as if checking where it is, then the arm rises."""
    return Animation("waking up", q, light, [
        Keyframe(0.90, {J4: lambda p: p[J4] + 0.60}, light=0.30),       # head lifts
        Keyframe(0.70, {J5: 0.60}, light=0.40),                          # looks left
        Keyframe(0.90, {J5: -0.60}, light=0.50),                         # looks right
        Keyframe(0.50, {J5: 0.0}, light=0.60),                           # back to centre
        Keyframe(1.50, {J2: POSE_ACTIVE[J2], J3: POSE_ACTIVE[J3],        # arm rises to the active pose
                        J4: POSE_ACTIVE[J4], J5: POSE_ACTIVE[J5]}, light=1.0),
        Keyframe(0.50, {}),                                              # settles, then tracking resumes
    ])


def waking_fast(q, light):
    """0.7 s. Straight back to the active pose."""
    return Animation("waking up (fast)", q, light, [
        Keyframe(0.70, {J2: POSE_ACTIVE[J2], J3: POSE_ACTIVE[J3], J4: POSE_ACTIVE[J4], J5: POSE_ACTIVE[J5]},
                 light=1.0),
    ])


class State(Enum):
    AWAKE = "awake"
    FALLING_ASLEEP = "falling asleep"
    ASLEEP = "asleep"
    WAKING_SLOW = "waking up"
    WAKING_FAST = "waking up (fast)"


@dataclass
class Command:
    """What to do this control step. policy=True: let the policy (or the user) drive the joints;
    otherwise drive the joint targets to q. light is the lamp brightness (0-1)."""
    policy: bool
    q: np.ndarray | None
    light: float
    state: State


class SleepController:
    def __init__(self, idle_seconds: float = 10.0, move_threshold: float = 0.02):
        self.idle_seconds, self.move_threshold = idle_seconds, move_threshold
        self.state = State.AWAKE
        self.anim: Animation | None = None
        self.anim_t0 = 0.0
        self.auto = False                 # was the current sleep automatic (idle)?
        self.last_activity = 0.0
        self.anchor = None                # target position at the last activity
        self.sleep_anchor = None          # target position when an automatic sleep began
        self._pending = None              # key pressed since the last update: "sleep" | "wake"
        self.light = 1.0

    # ------------------------------------------------------------------ inputs
    def press(self, key: str) -> None:
        """key: 'sleep' or 'wake'. Applied at the next update()."""
        if key not in ("sleep", "wake"):
            raise ValueError(key)
        self._pending = key

    def note_activity(self, t: float) -> None:
        """Something else counted as activity (e.g. the user moved a slider); restarts the idle timer."""
        self.last_activity = t

    def reset(self, t: float = 0.0, target=None) -> None:
        self.__init__(self.idle_seconds, self.move_threshold)
        self.last_activity = t
        self.anchor = None if target is None else np.array(target, float)

    # ------------------------------------------------------------------ internals
    def _start(self, maker, state, q, t):
        self.anim = maker(q, self.light)
        self.anim_t0 = t
        self.state = state

    def _moved(self, target, ref) -> bool:
        return ref is not None and np.linalg.norm(np.asarray(target) - ref) > self.move_threshold

    # ------------------------------------------------------------------ main step
    def update(self, t: float, q_now, target) -> Command:
        """t: time (s); q_now: current joint angles (5); target: the user's head position (3)."""
        target = np.asarray(target, float)
        key, self._pending = self._pending, None

        if self.anchor is None:
            self.anchor = target.copy()
        user_moved = self._moved(target, self.anchor)
        if user_moved or key:
            self.last_activity = t
            self.anchor = target.copy()

        s = self.state
        if key == "sleep" and s in (State.AWAKE, State.WAKING_SLOW, State.WAKING_FAST):
            self.auto = False
            self.sleep_anchor = None
            self._start(falling_asleep, State.FALLING_ASLEEP, q_now, t)
        elif key == "wake" and s == State.FALLING_ASLEEP:
            self._start(waking_fast, State.WAKING_FAST, q_now, t)
        elif key == "wake" and s == State.ASLEEP:
            self._start(waking_slow, State.WAKING_SLOW, q_now, t)
        elif s == State.AWAKE and t - self.last_activity >= self.idle_seconds:
            self.auto = True
            self._start(falling_asleep, State.FALLING_ASLEEP, q_now, t)
            self.sleep_anchor = target.copy()
        elif self.auto and s == State.FALLING_ASLEEP and self._moved(target, self.sleep_anchor):
            self._start(waking_fast, State.WAKING_FAST, q_now, t)
        elif self.auto and s == State.ASLEEP and self._moved(target, self.sleep_anchor):
            self._start(waking_slow, State.WAKING_SLOW, q_now, t)

        if self.state == State.AWAKE:
            self.light = 1.0
            return Command(True, None, self.light, self.state)
        if self.state == State.ASLEEP:
            self.light = 0.0
            return Command(False, self.anim.end_q.copy(), 0.0, self.state)

        q, light = self.anim.sample(t - self.anim_t0)
        self.light = light
        if t - self.anim_t0 >= self.anim.duration:
            if self.state == State.FALLING_ASLEEP:
                self.state = State.ASLEEP
            else:                                   # finished waking up
                self.state = State.AWAKE
                self.auto = False
                self.last_activity = t              # a fresh 10 s before it can doze off again
                self.anchor = target.copy()
        return Command(False, q, light, self.state)
