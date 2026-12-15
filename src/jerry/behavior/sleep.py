"""Sleep and wake behaviour for JERRY: keyframed animations and the state machine that runs them.

States
  AWAKE           the RL policy (or the user, in manual mode) drives the lamp
  FALLING_ASLEEP  9.7 s: head droops 4 times (losing strength), gives up, upper arm comes down,
                  lower arm comes to rest; light fades out
  ASLEEP          holds the rest pose (POSE_ASLEEP); light off
  WAKING_SLOW     5.0 s: head lifts, looks left and right, arm rises to POSE_ACTIVE; light fades up
  WAKING_FAST     0.7 s: straight back to POSE_ACTIVE; light back to full

  SCANNING        ~39 s: a slow 360 deg turn with the head sweeping up and down, recording the
                  surroundings for the workspace map (jerry.perception.workspace_map)

Triggers
  scan key  (F10)                     AWAKE            -> SCANNING   (F9 aborts it, F8 sleeps)
  sleep key (F8 in the viewer)        AWAKE or waking  -> FALLING_ASLEEP
  wake key  (F9)                      FALLING_ASLEEP   -> WAKING_FAST
                                      ASLEEP           -> WAKING_SLOW
  no activity for idle_seconds (30 s) AWAKE            -> FALLING_ASLEEP (automatic)
  the user touches a control          (note_activity(t, wake=True): a joint, brightness or mood slider)
                                      FALLING_ASLEEP   -> WAKING_FAST,  ASLEEP -> WAKING_SLOW
  the user moves (> move_threshold)   after an automatic sleep only: same as touching a control
"Activity" means the target (the user's head) moved more than move_threshold (2 cm), a key was pressed,
a control slider moved, or (in the viewer) the camera was moved.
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
ELBOW_SAFE = 2.1                  # deepest elbow fold that keeps the head ~11 cm off the desk with the shoulder up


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
    """9.7 s. Losing strength: the head droops four times, each deeper and slower, lifting back a little
    less each time; then it gives up and hangs; then the upper arm comes down (elbow folds); then the
    lower arm comes to rest (shoulder back) and it settles into the rest pose. The light fades out.

    The elbow folds only to ELBOW_SAFE (2.1 rad) while the shoulder is still up: folding further
    before the shoulder moves back would put the head into the desk."""
    base = q[J1]
    return Animation("falling asleep", q, light, [
        Keyframe(0.90, {J4: lambda p: p[J4] - 0.30, J5: lambda p: p[J5] * 0.7}, light=0.85),  # 1st droop
        Keyframe(0.60, {J4: lambda p: p[J4] + 0.24}),                                         # catches itself
        Keyframe(1.00, {J4: lambda p: p[J4] - 0.40, J5: lambda p: p[J5] * 0.5}, light=0.70),  # 2nd, deeper
        Keyframe(0.70, {J4: lambda p: p[J4] + 0.22}),                                         # lifts, weaker
        Keyframe(1.10, {J4: lambda p: p[J4] - 0.45}, light=0.55),                             # 3rd, deeper still
        Keyframe(0.70, {J4: lambda p: p[J4] + 0.14}),                                         # barely lifts
        Keyframe(1.30, {J4: 0.15, J5: 0.0}, light=0.40),                                      # 4th: gives up, hangs
        Keyframe(1.60, {J3: ELBOW_SAFE, J4: 0.22}, light=0.25),                               # upper arm comes down
        Keyframe(1.40, {J1: base, J2: POSE_ASLEEP[J2], J3: POSE_ASLEEP[J3],                   # lower arm comes to rest
                        J4: POSE_ASLEEP[J4] - 0.06}, light=0.10),
        Keyframe(0.40, {J4: POSE_ASLEEP[J4]}, light=0.0),                                     # settles; light off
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


class ScanAnimation:
    """Scan of the surroundings (~39 s): rise to the scan pose, turn a full 360 deg at a constant,
    slow speed (smooth start and stop) while the head sweeps up and down, then settle back.

    The head sweep (pitch 0.85 +/- 0.45 rad, period 6 s) plus the IR camera's 55 deg field of view
    covers roughly 50 deg below to 50 deg above the horizon all the way round."""

    RISE, SETTLE = 1.5, 1.5
    PITCH_MID, PITCH_AMP = 0.85, 0.45

    def __init__(self, q, light, turn_seconds: float = 36.0, sweep_period: float = 6.0):
        self.name = "scanning"
        self.start = np.array(q, float)
        self.start_light = float(light)
        b = self.start[J1]
        self.scan_pose = np.array([b, POSE_ACTIVE[J2], POSE_ACTIVE[J3], self.PITCH_MID, 0.0])
        self.turn_seconds, self.period = turn_seconds, sweep_period
        self.duration = self.RISE + turn_seconds + self.SETTLE
        self.end_q = np.array([b + 2 * np.pi, POSE_ACTIVE[J2], POSE_ACTIVE[J3], POSE_ACTIVE[J4], POSE_ACTIVE[J5]])
        self.end_light = 1.0

    def turning(self, t: float) -> bool:
        """True while the lamp is turning (the part worth recording)."""
        return self.RISE <= t < self.RISE + self.turn_seconds

    @staticmethod
    def _trapezoid(s: float, ramp: float = 0.1) -> float:
        """Fraction of the turn done: accelerates over the first 10 %, constant speed, decelerates."""
        s = min(max(s, 0.0), 1.0)
        v = 1.0 / (1.0 - ramp)
        if s < ramp:
            return v * s * s / (2 * ramp)
        if s < 1 - ramp:
            return v * (s - ramp / 2)
        return 1.0 - v * (1 - s) ** 2 / (2 * ramp)

    def _turn_pose(self, t: float) -> np.ndarray:
        tt = min(max(t - self.RISE, 0.0), self.turn_seconds)
        q = self.scan_pose.copy()
        q[J1] = self.scan_pose[J1] + 2 * np.pi * self._trapezoid(tt / self.turn_seconds)
        envelope = min(1.0, tt / 1.0, (self.turn_seconds - tt) / 1.0)     # fade the sweep in and out
        q[J4] = self.PITCH_MID + self.PITCH_AMP * envelope * np.sin(2 * np.pi * tt / self.period)
        return q

    def sample(self, t: float):
        if t < self.RISE:
            u = ease(t / self.RISE)
            return self.start + (self.scan_pose - self.start) * u, self.start_light + (1.0 - self.start_light) * u
        if t < self.RISE + self.turn_seconds:
            return self._turn_pose(t), 1.0
        u = ease((t - self.RISE - self.turn_seconds) / self.SETTLE)
        q0 = self._turn_pose(self.RISE + self.turn_seconds)
        return q0 + (self.end_q - q0) * u, 1.0


class State(Enum):
    AWAKE = "awake"
    FALLING_ASLEEP = "falling asleep"
    ASLEEP = "asleep"
    WAKING_SLOW = "waking up"
    WAKING_FAST = "waking up (fast)"
    SCANNING = "scanning"


@dataclass
class Command:
    """What to do this control step. policy=True: let the policy (or the user) drive the joints;
    otherwise drive the joint targets to q. light is the lamp brightness (0-1)."""
    policy: bool
    q: np.ndarray | None
    light: float
    state: State


class SleepController:
    def __init__(self, idle_seconds: float = 30.0, move_threshold: float = 0.02):
        self.idle_seconds, self.move_threshold = idle_seconds, move_threshold
        self.state = State.AWAKE
        self.anim: Animation | None = None
        self.anim_t0 = 0.0
        self.auto = False                 # was the current sleep automatic (idle)?
        self.last_activity = 0.0
        self.anchor = None                # target position at the last activity
        self.sleep_anchor = None          # target position when an automatic sleep began
        self._pending = None              # key pressed since the last update: "sleep" | "wake" | "scan"
        self.scan_finished = False        # set for one update when a scan completes
        self._touched = False             # a control was touched since the last update (wakes it)
        self.light = 1.0

    # ------------------------------------------------------------------ inputs
    def press(self, key: str) -> None:
        """key: 'sleep', 'wake' or 'scan'. Applied at the next update()."""
        if key not in ("sleep", "wake", "scan"):
            raise ValueError(key)
        self._pending = key

    def scanning_turn(self, t: float) -> bool:
        """True while a scan is in its 360 deg turn (when sensor frames should be recorded)."""
        return self.state == State.SCANNING and self.anim.turning(t - self.anim_t0)

    def note_activity(self, t: float, wake: bool = False) -> None:
        """Something else counted as activity; restarts the idle timer. wake=True (the user touched a
        control slider): also wakes the lamp if it is falling asleep (fast) or asleep (slow)."""
        self.last_activity = t
        self._touched = self._touched or wake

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
        touched, self._touched = self._touched, False
        if touched and key is None and self.state in (State.FALLING_ASLEEP, State.ASLEEP):
            key = "wake"
        self.scan_finished = False

        if self.anchor is None:
            self.anchor = target.copy()
        user_moved = self._moved(target, self.anchor)
        if user_moved or key:
            self.last_activity = t
            self.anchor = target.copy()

        s = self.state
        if key == "scan" and s == State.AWAKE:
            self.anim, self.anim_t0, self.state = ScanAnimation(q_now, self.light), t, State.SCANNING
        elif key == "wake" and s == State.SCANNING:
            self._start(waking_fast, State.WAKING_FAST, q_now, t)          # abort the scan
        elif key == "sleep" and s in (State.AWAKE, State.WAKING_SLOW, State.WAKING_FAST, State.SCANNING):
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
            else:                                   # finished waking up or scanning
                self.scan_finished = self.state == State.SCANNING
                self.state = State.AWAKE
                self.auto = False
                self.last_activity = t              # a fresh 10 s before it can doze off again
                self.anchor = target.copy()
        return Command(False, q, light, self.state)
