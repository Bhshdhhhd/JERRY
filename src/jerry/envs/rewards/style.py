"""Layer 2: mood definitions and style rewards.

Each mood changes three things on top of the Layer 1 gaze task:
  motion   speed_scale (fraction of each motor's speed limit) and action_filter (command smoothing)
  weights  overrides of the Layer 1 reward weights (jerry.envs.rewards.gaze.GazeRewardWeights)
  style    an extra reward describing how the mood should look

All style terms are dense (they give a signal everywhere, not only near the goal); run 2 of Layer 1
showed that sharp-only rewards stall learning.

  curious  leans toward you (eye ~30 cm from your face), head raised, quick
  sleepy   head drooped low, slow (35 % speed), heavy smoothing, tracks with a lag
  excited  lively head motion (bobbing, darting), no smoothness penalty
  shy      keeps its distance, head low, gazes 15-25 deg past you, more so when you are close
  awake    the lamp's normal active state: tracks you while holding its arm near the designed
           active pose (pose 1: shoulder -0.475 rad, elbow 1.4 rad); calm and efficient
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

MOODS = ("curious", "shy", "excited", "sleepy", "awake")   # fixed order of the one-hot mood input
LEGACY_MOODS = MOODS[:4]          # vocabulary of policies trained before 'awake' was added (27 observations)


@dataclass
class MoodSpec:
    speed_scale: float = 1.0
    action_filter: float = 0.0
    weights: dict = field(default_factory=dict)      # GazeRewardWeights overrides
    style: dict = field(default_factory=dict)        # parameters of the style terms below


MOOD_DEFAULTS = {
    "curious": MoodSpec(
        weights={"energy": 0.2},          # run 1 had 0.05 and the head wobbled at ~1.5 Hz
        style={"near": 0.30, "near_w": 1.0, "high_from": 0.20, "high_to": 0.50, "high_w": 0.6}),   # run 2 had 0.5 / 0.3: too weak once energy was 0.2
    "sleepy": MoodSpec(
        speed_scale=0.35, action_filter=0.6,
        weights={"track": 0.5, "coarse": 0.25},
        style={"low_from": 0.45, "low_to": 0.10, "low_w": 0.5}),
    "excited": MoodSpec(
        weights={"smooth": 0.0, "energy": 0.01},
        style={"speed_cap": 3.0, "speed_w": 0.3}),
    "shy": MoodSpec(
        weights={"track": 0.0, "coarse": 0.25},
        style={"offset_far": np.radians(15), "offset_near": np.radians(25), "near_d": 0.35, "far_d": 0.65,
               "offset_sigma": 0.15, "offset_w": 1.0, "far_from": 0.40, "far_to": 0.80, "far_w": 0.4,
               "low_from": 0.45, "low_to": 0.15, "low_w": 0.2}),
    "awake": MoodSpec(
        weights={"energy": 0.1},
        style={"pose_q2": -0.475, "pose_q3": 1.4, "pose_span": 1.0, "pose_w": 0.6}),
}


def _ramp(x, x0, x1):
    """0 at x0, 1 at x1, linear in between (works for x1 < x0 too)."""
    return float(np.clip((x - x0) / (x1 - x0), 0.0, 1.0))


def style_reward(mood: str, p: dict, *, theta: float, eye_dist: float, eye_height: float,
                 head_speed: float, q=None) -> dict:
    """Style terms for one step. theta: gaze error (rad); eye_dist: eye-to-target distance (m);
    eye_height: eye height above the desk (m); head_speed: |dq4| + |dq5| (rad/s);
    q: the 5 joint angles (rad), needed by 'awake'."""
    t = {}
    if mood == "curious":
        t["near"] = p["near_w"] * (1.0 - min(abs(eye_dist - p["near"]) / 0.5, 1.0))
        t["high"] = p["high_w"] * _ramp(eye_height, p["high_from"], p["high_to"])
    elif mood == "sleepy":
        t["low"] = p["low_w"] * _ramp(eye_height, p["low_from"], p["low_to"])
    elif mood == "excited":
        t["lively"] = p["speed_w"] * min(head_speed / p["speed_cap"], 1.0)
    elif mood == "shy":
        closeness = _ramp(eye_dist, p["far_d"], p["near_d"])            # 0 far .. 1 close
        offset = p["offset_far"] + (p["offset_near"] - p["offset_far"]) * closeness
        t["glance_past"] = p["offset_w"] * float(np.exp(-((theta - offset) / p["offset_sigma"]) ** 2))
        t["distance"] = p["far_w"] * _ramp(eye_dist, p["far_from"], p["far_to"])
        t["low"] = p["low_w"] * _ramp(eye_height, p["low_from"], p["low_to"])
    elif mood == "awake":
        off = abs(q[1] - p["pose_q2"]) + abs(q[2] - p["pose_q3"])
        t["pose"] = p["pose_w"] * (1.0 - min(off / p["pose_span"], 1.0))
    else:
        raise ValueError(f"unknown mood {mood!r}; expected one of {MOODS}")
    return t
