"""Record one video of every trained mood tracking the same target, one after another.

    python scripts/record/record_moods.py --run runs/layer2_moods_...
    python scripts/record/record_moods.py --run runs/layer2_moods_... --mode jumps --seconds 8
Each mood gets the same seed and target motion, so the only difference you see is the personality.
Output: results/videos/layer2_moods.mp4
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
from jerry.envs.mood_env import JerryMoodEnv
from jerry.utils.config import load_config
from jerry.utils.policy import TrainedPolicy

W, H = 1280, 720
COLOURS = {"curious": (80, 200, 255), "shy": (200, 160, 255), "excited": (60, 120, 255), "sleepy": (220, 180, 120)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--mode", default="smooth", choices=["smooth", "still", "jumps", "drift"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seconds", type=float, default=10.0, help="per mood")
    ap.add_argument("--out", default=str(REPO_ROOT / "results" / "videos" / "layer2_moods.mp4"))
    args = ap.parse_args()

    env = JerryMoodEnv(**load_config(Path(args.run) / "config.yaml")["env"].get("kwargs", {}))
    policy = TrainedPolicy(args.run)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    scene, head = mujoco.Renderer(env.m, H, W), mujoco.Renderer(env.m, 240, 320)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.25, 0.0, 0.25]
    cam.distance, cam.azimuth, cam.elevation = 1.25, 145, -15
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), int(round(1 / env.dt)), (W, H))
    steps = int(round(args.seconds / env.dt))

    for mood in env.moods:
        obs, _ = env.reset(seed=args.seed, options={"mood": mood, "target_mode": args.mode})
        for _ in range(steps):
            a, _ = policy.predict(obs)
            obs, r, term, trunc, info = env.step(a)
            scene.update_scene(env.d, camera=cam)
            frame = cv2.cvtColor(scene.render(), cv2.COLOR_RGB2BGR)
            head.update_scene(env.d, camera="rgb_cam")
            inset = cv2.cvtColor(head.render(), cv2.COLOR_RGB2BGR)
            cv2.drawMarker(inset, (160, 120), (255, 255, 255), cv2.MARKER_CROSS, 16, 1)
            frame[H - 260:H - 20, W - 340:W - 20] = inset
            cv2.rectangle(frame, (W - 341, H - 261), (W - 19, H - 19), (255, 255, 255), 1)
            col = COLOURS.get(mood, (255, 255, 255))
            cv2.putText(frame, f"mood: {mood}", (24, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.6, col, 3, cv2.LINE_AA)
            cv2.putText(frame, "one policy, different personalities", (24, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(frame, f"gaze error {info['gaze_err_deg']:5.1f} deg   eye height {info['eye_height'] * 100:4.0f} cm   "
                        f"eye-target {info['eye_dist'] * 100:4.0f} cm", (24, H - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            writer.write(frame)
            if term or trunc:
                break
    writer.release()
    to_h264(out)                     # browser/GitHub-playable, smaller
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
