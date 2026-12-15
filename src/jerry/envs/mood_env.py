"""Layer 2 environment: JerryMoodEnv (Gymnasium id JerryMood-v0).

The Layer 1 gaze task, done in a chosen personality. Each episode picks a mood from `moods`;
the policy sees it as a one-hot vector over `mood_vocab` appended to the Layer 1 observation
(23 + 5 = 28 numbers, order: curious, shy, excited, sleepy, awake). Policies trained before 'awake'
existed used the first four moods only (27 numbers); their run configs set mood_vocab accordingly. The mood sets the motor speed scale, the action filter,
the Layer 1 reward weights and an extra style reward (jerry.envs.rewards.style).

Choose the mood for an episode with reset(options={"mood": "sleepy"}), or switch it live with
set_mood() (used by the viewer's mood slider).
"""
from __future__ import annotations

from dataclasses import asdict, replace

import numpy as np
from gymnasium import spaces

from jerry.envs.gaze_env import JerryGazeEnv
from jerry.envs.rewards.gaze import GazeRewardWeights
from jerry.envs.rewards.style import MOOD_DEFAULTS, MOODS, MoodSpec, style_reward
from jerry.sim.lamp import MAX_SPEED, gaze_frame


class JerryMoodEnv(JerryGazeEnv):
    def __init__(self, moods=("curious", "sleepy"), mood_overrides: dict | None = None,
                 mood_vocab=None, **gaze_kwargs):
        super().__init__(**gaze_kwargs)
        self.vocab = tuple(mood_vocab) if mood_vocab else MOODS
        unknown = set(moods) - set(self.vocab)
        if unknown:
            raise ValueError(f"unknown moods {unknown}; expected some of {self.vocab}")
        self.moods = tuple(moods)
        self.specs = {}
        for name in MOODS:
            base = MOOD_DEFAULTS[name]
            o = (mood_overrides or {}).get(name, {})
            self.specs[name] = MoodSpec(
                speed_scale=o.get("speed_scale", base.speed_scale),
                action_filter=o.get("action_filter", base.action_filter),
                weights={**base.weights, **o.get("weights", {})},
                style={**base.style, **o.get("style", {})})
        self.base_weights: GazeRewardWeights = self.w
        self.base_filter = self.action_filter
        self.observation_space = spaces.Box(-np.inf, np.inf, (23 + len(self.vocab),), np.float32)
        self.mood = self.moods[0]

    # ------------------------------------------------------------------ mood control
    def set_mood(self, mood: str) -> None:
        spec = self.specs[mood]
        self.mood = mood
        self.speed_limit = MAX_SPEED * spec.speed_scale
        self.action_filter = spec.action_filter
        self.w = replace(self.base_weights, **spec.weights)

    def mood_onehot(self) -> np.ndarray:
        v = np.zeros(len(self.vocab), np.float32)
        v[self.vocab.index(self.mood)] = 1.0
        return v

    def observe(self) -> np.ndarray:
        return np.concatenate([super().observe(), self.mood_onehot()]).astype(np.float32)

    # ------------------------------------------------------------------ Gym API
    def reset(self, *, seed=None, options=None):
        _, info = super().reset(seed=seed, options=options)
        mood = (options or {}).get("mood")
        if mood is None:
            mood = self.moods[self.np_random.integers(len(self.moods))]
        self.set_mood(mood)
        info["mood"] = mood
        return self.observe(), info

    def step(self, action):
        obs, reward, term, trunc, info = super().step(action)
        d = self.d
        eye, _ = gaze_frame(d)
        terms = style_reward(
            self.mood, self.specs[self.mood].style,
            theta=np.radians(info["gaze_err_deg"]),
            eye_dist=float(np.linalg.norm(d.mocap_pos[0] - eye)),
            eye_height=float(eye[2]),
            head_speed=float(np.abs(d.qvel[self.vadr][3:5]).sum()),
            q=d.qpos[self.qadr])
        reward += sum(terms.values())
        info.update({f"s_{k}": v for k, v in terms.items()})
        info["mood"] = self.mood
        info["eye_height"] = float(eye[2])
        info["eye_dist"] = float(np.linalg.norm(d.mocap_pos[0] - eye))
        return obs, reward, term, trunc, info

    def config(self) -> dict:
        return {**super().config(), "moods": list(self.moods),
                "specs": {k: asdict(v) for k, v in self.specs.items()}}
