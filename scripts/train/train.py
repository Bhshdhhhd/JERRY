"""Train a PPO policy from a YAML config.

    python scripts/train/train.py --config configs/layer1_gaze.yaml
    python scripts/train/train.py --config configs/layer1_gaze.yaml --timesteps 100000 --name smoke

Writes runs/<name>_<date>_s<seed>/ containing:
    config.yaml            the exact config used (reproducibility)
    model.zip, vecnormalize.pkl         final policy and observation normaliser
    best/best_model.zip, best/vecnormalize.pkl   best policy by evaluation return
    checkpoints/           periodic snapshots
    tb/                    TensorBoard logs:  tensorboard --logdir runs
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import (BaseCallback, CallbackList, CheckpointCallback,
                                                EvalCallback)
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from jerry import REPO_ROOT
from jerry.envs.gaze_env import JerryGazeEnv
from jerry.envs.mood_env import JerryMoodEnv
from jerry.utils.config import load_config, save_config

ENVS = {"JerryGaze-v0": JerryGazeEnv, "JerryMood-v0": JerryMoodEnv}


class CurriculumCallback(BaseCallback):
    """Over ramp_fraction of training, ramps the target speed (start_speed -> end_speed) and the
    penalty weights (penalty_start -> 1.0), so the policy learns to track first, then to be smooth."""

    def __init__(self, total, cfg):
        super().__init__()
        self.total, self.c = total, cfg

    def _on_rollout_start(self):
        c = self.c
        frac = min(1.0, self.num_timesteps / max(1, c["ramp_fraction"] * self.total))
        speed = c["start_speed"] + (c["end_speed"] - c["start_speed"]) * frac
        pen = c.get("penalty_start", 1.0) + (1.0 - c.get("penalty_start", 1.0)) * frac
        self.training_env.env_method("set_speed_scale", speed)
        self.training_env.env_method("set_penalty_scale", pen)
        self.logger.record("curriculum/target_speed", speed)
        self.logger.record("curriculum/penalty_scale", pen)

    def _on_step(self):
        return True


class InfoLogger(BaseCallback):
    """Logs gaze error and each reward term (averaged over the rollout) to TensorBoard."""

    def _on_rollout_start(self):
        self.buf = {}

    def _on_step(self):
        for info in self.locals["infos"]:
            for k, v in info.items():
                if k in ("gaze_err_deg", "eye_height", "eye_dist") or k.startswith(("r_", "s_")):
                    self.buf.setdefault(k, []).append(v)
        return True

    def _on_rollout_end(self):
        for k, v in self.buf.items():
            self.logger.record(f"jerry/{k}", float(np.mean(v)))


class SaveVecNormalizeOnBest(BaseCallback):
    def __init__(self, vec, path):
        super().__init__()
        self.vec, self.path = vec, path

    def _on_step(self):
        self.vec.save(str(self.path))
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/layer1_gaze.yaml")
    ap.add_argument("--timesteps", type=int, help="override run.total_timesteps")
    ap.add_argument("--n-envs", type=int, help="override run.n_envs")
    ap.add_argument("--seed", type=int, help="override run.seed")
    ap.add_argument("--name", help="override run.name")
    args = ap.parse_args()

    cfg = load_config(args.config)
    run = cfg["run"]
    for key, val in [("total_timesteps", args.timesteps), ("n_envs", args.n_envs), ("seed", args.seed), ("name", args.name)]:
        if val is not None:
            run[key] = val
    total, n_envs, seed = int(run["total_timesteps"]), int(run["n_envs"]), int(run["seed"])
    run_dir = REPO_ROOT / "runs" / f"{run['name']}_{time.strftime('%Y%m%d-%H%M')}_s{seed}"
    (run_dir / "best").mkdir(parents=True, exist_ok=True)
    save_config(cfg, run_dir / "config.yaml")
    torch.set_num_threads(1)

    env_cls = ENVS[cfg["env"]["id"]]
    kwargs = cfg["env"].get("kwargs", {})
    vec_cls = SubprocVecEnv if n_envs > 1 else DummyVecEnv
    venv = make_vec_env(env_cls, n_envs=n_envs, seed=seed, env_kwargs=kwargs, vec_env_cls=vec_cls)
    venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=cfg["ppo"]["gamma"])
    eval_env = VecNormalize(make_vec_env(env_cls, n_envs=1, seed=seed + 10_000, env_kwargs=kwargs),
                            training=False, norm_reward=False)

    p = dict(cfg["ppo"])
    act = {"tanh": torch.nn.Tanh, "relu": torch.nn.ReLU}[p.pop("activation", "tanh")]
    arch = p.pop("net_arch", [256, 256])
    model = PPO("MlpPolicy", venv, seed=seed, device="cpu", verbose=1, tensorboard_log=str(run_dir / "tb"),
                policy_kwargs=dict(net_arch=dict(pi=arch, vf=arch), activation_fn=act), **p)

    ev = cfg.get("eval", {})
    cur = cfg.get("curriculum")
    callbacks = [
        InfoLogger(),
        CheckpointCallback(save_freq=max(1, run.get("checkpoint_every", 250_000) // n_envs),
                           save_path=str(run_dir / "checkpoints"), save_vecnormalize=True),
        EvalCallback(eval_env, n_eval_episodes=ev.get("episodes", 20),
                     eval_freq=max(1, ev.get("every", 100_000) // n_envs),
                     best_model_save_path=str(run_dir / "best"), log_path=str(run_dir / "eval"),
                     deterministic=True,
                     callback_on_new_best=SaveVecNormalizeOnBest(venv, run_dir / "best" / "vecnormalize.pkl")),
    ]
    if cur:
        callbacks.append(CurriculumCallback(total, cur))

    print(f"Training {total:,} steps with {n_envs} envs -> {run_dir}")
    t0 = time.time()
    model.learn(total_timesteps=total, callback=CallbackList(callbacks), progress_bar=False)
    model.save(run_dir / "model.zip")
    venv.save(str(run_dir / "vecnormalize.pkl"))
    print(f"Done in {(time.time() - t0) / 60:.1f} min. Run folder: {run_dir}")


if __name__ == "__main__":
    main()
