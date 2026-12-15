"""Record a demo video of a controller tracking the target.

    python scripts/record/record_gaze.py --run runs/layer1_gaze_...            # trained policy
    python scripts/record/record_gaze.py --jacobian                            # Jacobian baseline
Options: --mode smooth|still|jumps|drift (default: one episode of each), --seed, --out.
The video shows the scene, the head camera (inset) and the live gaze error.
"""
import argparse
import os
import sys
from pathlib import Path

if sys.platform == "darwin":
    os.environ.setdefault("MUJOCO_GL", "cgl")

import cv2
import mujoco
import numpy as np

from jerry import REPO_ROOT
from jerry.utils.video import to_h264
from jerry.controllers.jacobian import JacobianTracker
from jerry.envs.gaze_env import JerryGazeEnv
from jerry.sim.targets import MODES
from jerry.utils.config import load_config
from jerry.utils.policy import TrainedPolicy

W, H = 1280, 720


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    ap.add_argument("--jacobian", "--baseline", dest="baseline", action="store_true",
                    help="record the Jacobian baseline controller instead of a policy")
    ap.add_argument("--mode", choices=MODES)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out")
    args = ap.parse_args()
    if not args.run and not args.baseline:
        ap.error("give --run <model or run dir> or --jacobian")

    kwargs = load_config(Path(args.run) / "config.yaml")["env"].get("kwargs", {}) if args.run else {}
    env = JerryGazeEnv(**kwargs)
    ctl = JacobianTracker(env) if args.baseline else TrainedPolicy(args.run)
    title = "Jacobian baseline" if args.baseline else "RL policy (PPO)"
    out = Path(args.out) if args.out else REPO_ROOT / "results" / "videos" / f"layer1_{'jacobian' if args.baseline else 'policy'}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)

    scene = mujoco.Renderer(env.m, H, W)
    head = mujoco.Renderer(env.m, 240, 320)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.25, 0.0, 0.25]
    cam.distance, cam.azimuth, cam.elevation = 1.25, 145, -15
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), int(round(1 / env.dt)), (W, H))

    for mode in ([args.mode] if args.mode else MODES):
        obs, _ = env.reset(seed=args.seed, options={"target_mode": mode})
        for _ in range(env.max_steps):
            a, _ = ctl.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(a)
            scene.update_scene(env.d, camera=cam)
            frame = cv2.cvtColor(scene.render(), cv2.COLOR_RGB2BGR)
            head.update_scene(env.d, camera="rgb_cam")
            inset = cv2.cvtColor(head.render(), cv2.COLOR_RGB2BGR)
            cv2.drawMarker(inset, (160, 120), (255, 255, 255), cv2.MARKER_CROSS, 16, 1)
            frame[H - 260:H - 20, W - 340:W - 20] = inset
            cv2.rectangle(frame, (W - 341, H - 261), (W - 19, H - 19), (255, 255, 255), 1)
            cv2.putText(frame, "head camera", (W - 335, H - 268), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            err = info["gaze_err_deg"]
            col = (80, 220, 80) if err < 5 else (60, 180, 255) if err < 15 else (80, 80, 255)
            cv2.putText(frame, f"{title}  |  target: {mode}", (24, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(frame, f"gaze error {err:5.1f} deg", (24, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2, cv2.LINE_AA)
            writer.write(frame)
            if term or trunc:
                break
    writer.release()
    to_h264(out)                     # browser/GitHub-playable, smaller
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
