"""Load a trained run (PPO model + observation normaliser) for evaluation or live use."""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO


class TrainedPolicy:
    """Wraps a run directory: best/best_model.zip + best/vecnormalize.pkl, or model.zip + vecnormalize.pkl."""

    def __init__(self, run_dir, which: str = "best"):
        run = Path(run_dir)
        options = {"best": (run / "best" / "best_model.zip", run / "best" / "vecnormalize.pkl"),
                   "final": (run / "model.zip", run / "vecnormalize.pkl")}
        order = ["best", "final"] if which == "best" else ["final"]
        found = next((options[k] for k in order if options[k][0].exists() and options[k][1].exists()), None)
        if found is None:
            raise FileNotFoundError(f"no trained model + vecnormalize.pkl found in {run}")
        path, norm = found
        self.model = PPO.load(path, device="cpu")
        self.model_path = path
        with open(norm, "rb") as f:
            vn = pickle.load(f)
        self.mean, self.var = vn.obs_rms.mean, vn.obs_rms.var
        self.eps, self.clip = vn.epsilon, vn.clip_obs

    def normalize(self, obs):
        return np.clip((obs - self.mean) / np.sqrt(self.var + self.eps), -self.clip, self.clip)

    def predict(self, obs, deterministic: bool = True):
        action, _ = self.model.predict(self.normalize(np.asarray(obs, np.float32)), deterministic=deterministic)
        return action, None
