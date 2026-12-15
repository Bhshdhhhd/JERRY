"""Layer 2 evaluation: do the moods really move differently?

    python scripts/eval/evaluate_moods.py --run runs/layer2_moods_...
    python scripts/eval/evaluate_moods.py --run runs/layer2_moods_... --reference runs/layer1_run3_...

Runs every trained mood on the same seeds and target motions, and reports per mood:
gaze error, eye-to-target distance, eye height, head speed, re-acquire time after a jump
(a measure of lag) and energy. --reference adds the Layer 1 policy as a neutral baseline.
Writes results/layer2/eval.md and .csv.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from jerry import REPO_ROOT
from jerry.envs.gaze_env import JerryGazeEnv
from jerry.envs.mood_env import JerryMoodEnv
from jerry.sim.lamp import gaze_frame
from jerry.utils.config import load_config
from jerry.utils.metrics import episode_metrics
from jerry.utils.policy import TrainedPolicy

MODES = ("smooth", "still", "jumps")
COLS = [("mean_err_deg", "Gaze err (deg)", 1), ("eye_dist_m", "Eye-target dist (m)", 2),
        ("eye_height_m", "Eye height (m)", 2), ("head_speed", "Head speed (rad/s)", 2),
        ("reacquire_s", "Re-acquire (s)", 2), ("energy_j", "Energy (J)", 2), ("jerk_rms", "Jerk RMS", 0)]


def run_episode(env, policy, seed, mode, mood=None):
    opts = {"target_mode": mode}
    if mood:
        opts["mood"] = mood
    obs, _ = env.reset(seed=seed, options=opts)
    err, q, en, jumps, dist, height, hspeed = [], [], [], [], [], [], []
    for t in range(env.max_steps):
        a, _ = policy.predict(obs)
        obs, r, term, trunc, info = env.step(a)
        eye, _ = gaze_frame(env.d)
        err.append(info["gaze_err_deg"]); q.append(env.d.qpos[env.qadr].copy()); en.append(info["energy_j"])
        dist.append(np.linalg.norm(env.d.mocap_pos[0] - eye)); height.append(eye[2])
        hspeed.append(np.abs(env.d.qvel[env.vadr][3:5]).sum())
        if info["jumped"]:
            jumps.append(t)
        if term or trunc:
            break
    m = episode_metrics(err, q, en, jumps, env.dt)
    m.update(eye_dist_m=float(np.mean(dist)), eye_height_m=float(np.mean(height)), head_speed=float(np.mean(hspeed)))
    return m


def evaluate(env, policy, episodes, mood=None):
    eps = [run_episode(env, policy, s, mode, mood) for mode in MODES for s in range(episodes)]
    return {k: float(np.nanmean([e[k] for e in eps])) for k, *_ in COLS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="Layer 2 run directory")
    ap.add_argument("--reference", help="optional Layer 1 run directory, shown as 'neutral (Layer 1)'")
    ap.add_argument("--episodes", type=int, default=10, help="episodes per target mode")
    ap.add_argument("--out", default="results/layer2/eval")
    args = ap.parse_args()

    cfg = load_config(Path(args.run) / "config.yaml")["env"].get("kwargs", {})
    env = JerryMoodEnv(**cfg)
    policy = TrainedPolicy(args.run)
    rows = []
    if args.reference:
        ref_env = JerryGazeEnv(**load_config(Path(args.reference) / "config.yaml")["env"].get("kwargs", {}))
        rows.append({"mood": "neutral (Layer 1)", **evaluate(ref_env, TrainedPolicy(args.reference), args.episodes)})
    for mood in env.moods:
        rows.append({"mood": mood, **evaluate(env, policy, args.episodes, mood)})
    for r in rows:
        print(f"{r['mood']:18s} " + "  ".join(f"{k}={r[k]:.2f}" for k, *_ in COLS))

    out = REPO_ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out.with_suffix(".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["mood"] + [k for k, *_ in COLS])
        w.writeheader(); w.writerows(rows)
    lines = ["| Mood | " + " | ".join(h for _, h, _ in COLS) + " |", "|" + "---|" * (1 + len(COLS))]
    for r in rows:
        lines.append(f"| {r['mood']} | " + " | ".join("-" if np.isnan(r[k]) else f"{r[k]:.{dp}f}" for k, _, dp in COLS) + " |")
    out.with_suffix(".md").write_text(
        f"# Layer 2 evaluation\n\nPolicy: `{policy.model_path}`  \n{args.episodes} episodes x {len(MODES)} target "
        f"motions ({', '.join(MODES)}) per mood, same seeds for every mood.\n\n" + "\n".join(lines) + "\n")
    print(f"\nWrote {out.with_suffix('.md')} and .csv")


if __name__ == "__main__":
    main()
