"""Motion of the look-at target (the user's head) for Layer 1.

Each episode picks one motion mode so the policy cannot memorise a single path:
  smooth  random sum-of-sines path
  still   holds one position
  jumps   holds, then jumps to a new random spot every 1.5-3 s
  drift   slow constant-speed sweep that bounces at the limits
Positions are sampled in cylindrical coordinates around the lamp's base:
radius 0.4-0.9 m, azimuth +/-100 deg (0 = in front, +x), height 0.25-0.55 m.
`speed_scale` (0-1) slows every motion down, for a training curriculum.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

MODES = ("smooth", "still", "jumps", "drift")


@dataclass
class TargetConfig:
    radius: tuple = (0.4, 0.9)
    azimuth_deg: tuple = (-100.0, 100.0)
    height: tuple = (0.25, 0.55)
    mode_probs: dict = field(default_factory=lambda: {"smooth": 0.5, "still": 0.1, "jumps": 0.25, "drift": 0.15})
    jump_interval: tuple = (1.5, 3.0)
    max_ang_speed: float = 1.2      # rad/s of azimuth at speed_scale = 1


class TargetMotion:
    def __init__(self, cfg: TargetConfig | None = None, rng: np.random.Generator | None = None):
        self.cfg = cfg or TargetConfig()
        self.rng = rng or np.random.default_rng()
        self.speed_scale = 1.0
        self.mode = "still"
        self.jumped_at: list[float] = []     # times of jumps (for evaluation)

    # ---- sampling helpers -------------------------------------------------
    def _rand_point(self):
        c = self.cfg
        return np.array([self.rng.uniform(*c.radius),
                         np.radians(self.rng.uniform(*c.azimuth_deg)),
                         self.rng.uniform(*c.height)])

    @staticmethod
    def to_xyz(cyl):
        r, a, z = cyl
        return np.array([r * np.cos(a), r * np.sin(a), z])

    def _clip(self, cyl):
        c = self.cfg
        return np.array([np.clip(cyl[0], *c.radius),
                         np.clip(cyl[1], *np.radians(c.azimuth_deg)),
                         np.clip(cyl[2], *c.height)])

    # ---- episode API ------------------------------------------------------
    def reset(self, mode: str | None = None) -> np.ndarray:
        c, rng = self.cfg, self.rng
        if mode is None:
            names = list(c.mode_probs)
            p = np.array([c.mode_probs[n] for n in names], float)
            mode = names[rng.choice(len(names), p=p / p.sum())]
        self.mode = mode
        self.center = self._rand_point()
        self.jumped_at = []
        s = max(self.speed_scale, 0.05)
        if mode == "smooth":
            # amplitudes (radius, azimuth, height) and angular frequencies for 2 sines per axis
            self.amp = rng.uniform([0.05, 0.3, 0.04], [0.2, 1.0, 0.12], size=(2, 3)) / 2
            self.freq = rng.uniform(0.2, 1.0, size=(2, 3)) * s
            self.phase = rng.uniform(0, 2 * np.pi, size=(2, 3))
        elif mode == "jumps":
            self.next_jump = rng.uniform(*c.jump_interval)
        elif mode == "drift":
            self.vel = np.array([0.0, rng.choice([-1, 1]) * rng.uniform(0.2, 0.6) * c.max_ang_speed * s, 0.0])
        self.cyl = self.center.copy()
        return self.to_xyz(self.cyl)

    def position(self, t: float) -> np.ndarray:
        """Target position at time t (s since reset). Call with increasing t."""
        c = self.cfg
        if self.mode == "smooth":
            off = (self.amp * np.sin(self.freq * t + self.phase)).sum(axis=0)
            self.cyl = self._clip(self.center + off)
        elif self.mode == "jumps":
            if t >= self.next_jump:
                self.cyl = self._rand_point()
                self.jumped_at.append(t)
                self.next_jump = t + self.rng.uniform(*c.jump_interval)
        elif self.mode == "drift":
            lo, hi = np.radians(c.azimuth_deg)
            self.cyl = self.center + self.vel * t
            # bounce the azimuth between the limits (triangle wave)
            span = hi - lo
            u = (self.cyl[1] - lo) % (2 * span)
            self.cyl[1] = lo + (u if u <= span else 2 * span - u)
        return self.to_xyz(self.cyl)
