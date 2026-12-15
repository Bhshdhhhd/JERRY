"""Evaluate Layer 1 controllers on fixed seeds and write a metrics table.

    python scripts/eval/evaluate_gaze.py                                   # Jacobian baseline only
    python scripts/eval/evaluate_gaze.py --run runs/layer1_gaze_...        # baseline vs trained policy

Each target mode (smooth, still, jumps, drift) is run for --episodes episodes with the same
seeds for every controller. Results: results/layer1/eval.md and results/layer1/eval.csv.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from jerry import REPO_ROOT
from jerry.controllers.jacobian import JacobianTracker
from jerry.envs.gaze_env import JerryGazeEnv
from jerry.sim.targets import MODES
from jerry.utils.config import load_config
from jerry.utils.metrics import episode_metrics
from jerry.utils.policy import TrainedPolicy

COLS = ["mean_err_deg", "median_err_deg", "within_5deg_pct", "reacquire_s", "jerk_rms", "energy_j", "return"]


def run_episode(env, ctl, seed, mode):
    obs, _ = env.reset(seed=seed, options={"target_mode": mode})
    err, q, en, jumps, ret = [], [], [], [], 0.0
    for t in range(env.max_steps):
        a, _ = ctl.predict(obs, deterministic=True)
        obs, r, term, trunc, info = env.step(a)
        ret += r
        err.append(info["gaze_err_deg"]); q.append(env.d.qpos[env.qadr].copy()); en.append(info["energy_j"])
        if info["jumped"]:
            jumps.append(t)
        if term or trunc:
            break
    out = episode_metrics(err, q, en, jumps, env.dt)
    out["return"] = ret
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", help="run directory of a trained policy")
    ap.add_argument("--which", default="best", choices=["best", "final"])
    ap.add_argument("--episodes", type=int, default=20, help="episodes per target mode")
    ap.add_argument("--out", default="results/layer1/eval")
    args = ap.parse_args()

    kwargs = {}
    if args.run:
        kwargs = load_config(Path(args.run) / "config.yaml")["env"].get("kwargs", {})
    env = JerryGazeEnv(**kwargs)
    controllers = {"Jacobian baseline": JacobianTracker(env)}
    if args.run:
        controllers["RL policy"] = TrainedPolicy(args.run, args.which)

    rows = []
    for name, ctl in controllers.items():
        for mode in MODES:
            eps = [run_episode(env, ctl, seed, mode) for seed in range(args.episodes)]
            row = {"controller": name, "target": mode}
            row.update({c: float(np.nanmean([e[c] for e in eps])) for c in COLS})
            rows.append(row)
            print(f"{name:18s} {mode:7s} " + "  ".join(f"{c}={row[c]:.2f}" for c in COLS))

    out = REPO_ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out.with_suffix(".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["controller", "target"] + COLS)
        w.writeheader(); w.writerows(rows)
    head = "| Controller | Target | Mean err (deg) | Median err (deg) | Within 5 deg (%) | Re-acquire (s) | Jerk RMS (rad/s^3) | Energy (J) | Return |"
    lines = [head, "|" + "---|" * 9]
    for r in rows:
        re = "-" if np.isnan(r["reacquire_s"]) else f"{r['reacquire_s']:.2f}"
        lines.append(f"| {r['controller']} | {r['target']} | {r['mean_err_deg']:.1f} | {r['median_err_deg']:.1f} | "
                     f"{r['within_5deg_pct']:.0f} | {re} | {r['jerk_rms']:.0f} | {r['energy_j']:.2f} | {r['return']:.0f} |")
    src = f"Policy: `{controllers['RL policy'].model_path}`  \n" if args.run else ""
    out.with_suffix(".md").write_text(f"# Layer 1 evaluation\n\n{src}{args.episodes} episodes per target mode, seeds 0-{args.episodes - 1}, 10 s each.\n\n" + "\n".join(lines) + "\n")
    print(f"\nWrote {out.with_suffix('.md')} and .csv")


if __name__ == "__main__":
    main()
