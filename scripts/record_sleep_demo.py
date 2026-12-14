"""Record a demo of the sleep/wake behaviour: every transition, on a fixed timeline.

    python scripts/record_sleep_demo.py --run runs/layer2_...      # awake = the trained policy
    python scripts/record_sleep_demo.py                            # no policy: awake = holds the active pose

Timeline (simulation seconds):
   0-4    awake, tracking you as you move
   4      F8  -> falls asleep (3 s: head droops, nods, arm folds, light fades) -> asleep, light off
   9      F9  -> wakes up slowly (5 s: head lifts, looks left and right, arm rises)
  14-17   awake, tracking you
  17-27   you hold still for 10 s (shown at 4x speed)  -> dozes off by itself
  32      you move -> it wakes up by itself
  39      F8, then F9 at 40.5 while still dozing off -> fast wake-up (0.7 s)
Output: results/videos/sleep_wake_demo.mp4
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

from dume import REPO_ROOT
from dume.behavior.sleep import State
from dume.envs.gaze_env import DumeGazeEnv
from dume.envs.mood_env import DumeMoodEnv
from dume.runtime.live import LampRuntime
from dume.utils.config import load_config
from dume.utils.policy import TrainedPolicy

W, H = 1280, 720
KEYS = {4.0: "sleep", 9.0: "wake", 39.0: "sleep", 40.5: "wake"}
MOVING = [(0.0, 4.0), (14.0, 17.0), (32.0, 39.0), (41.2, 44.0)]
FAST_FORWARD = (18.0, 26.5)          # long idle stretch rendered at 4x
END = 44.0
STATE_COLOUR = {State.AWAKE: (90, 220, 90), State.FALLING_ASLEEP: (60, 170, 255), State.ASLEEP: (230, 160, 90),
                State.WAKING_SLOW: (80, 230, 255), State.WAKING_FAST: (80, 230, 255)}
CAPTIONS = [(0, "Awake: the policy tracks you"), (4, "F8 pressed: falling asleep"), (7, "Asleep: rest pose, light off"),
            (9, "F9 pressed: waking up slowly"), (14, "Awake: tracking you again"),
            (17, "You hold still..."), (27, "10 s with no movement: dozing off by itself"),
            (30, "Asleep"), (32, "You move: it wakes up by itself"), (37, "Awake"),
            (39, "F8 pressed: falling asleep..."), (40.5, "F9 while still dozing: fast wake-up"), (41.2, "Awake")]


def moving(t):
    return any(a <= t < b for a, b in MOVING)


def caption(t):
    return [c for s, c in CAPTIONS if t >= s][-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", help="Layer 2 run with an 'awake' mood (or any gaze policy)")
    ap.add_argument("--out", default=str(REPO_ROOT / "results" / "videos" / "sleep_wake_demo.mp4"))
    args = ap.parse_args()

    policy = None
    if args.run:
        cfg = load_config(Path(args.run) / "config.yaml")["env"]
        env = (DumeMoodEnv if cfg["id"] == "DumeMood-v0" else DumeGazeEnv)(**cfg.get("kwargs", {}))
        policy = TrainedPolicy(args.run)
    else:
        env = DumeGazeEnv()
    env.reset(seed=0, options={"target_mode": "still"})
    m, d = env.m, env.d
    key = m.key("active")
    d.qpos[:] = key.qpos
    d.ctrl[env.act] = key.qpos[env.qadr]
    d.mocap_pos[0] = [0.55, 0.0, 0.38]
    mujoco.mj_forward(m, d)
    rt = LampRuntime(env, policy)
    rt.reset(0.0)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    scene, head = mujoco.Renderer(m, H, W), mujoco.Renderer(m, 240, 320)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.22, 0.0, 0.22]
    cam.distance, cam.azimuth, cam.elevation = 1.15, 150, -14
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), int(round(1 / env.dt)), (W, H))

    t, k, pressed_until, last_key = 0.0, 0, -1.0, ""
    target_t = 0.0                                  # time along the target's path (advances only when moving)
    while t < END:
        for kt, name in KEYS.items():
            if abs(t - kt) < env.dt / 2:
                rt.press(name)
                pressed_until, last_key = t + 1.0, "F8" if name == "sleep" else "F9"
        old = d.mocap_pos[0].copy()
        if moving(t):
            target_t += env.dt
            d.mocap_pos[0] = [0.55, 0.20 * np.sin(0.6 * target_t), 0.38 + 0.05 * np.sin(1.1 * target_t)]
        env._target_vel = (d.mocap_pos[0] - old) / env.dt
        cmd = rt.control(t)
        for _ in range(env.frame_skip):
            mujoco.mj_step(m, d)
        t += env.dt
        k += 1
        fast = FAST_FORWARD[0] <= t < FAST_FORWARD[1]
        if fast and k % 4:
            continue

        scene.update_scene(d, camera=cam)
        frame = cv2.cvtColor(scene.render(), cv2.COLOR_RGB2BGR)
        head.update_scene(d, camera="rgb_cam")
        inset = cv2.cvtColor(head.render(), cv2.COLOR_RGB2BGR)
        frame[H - 260:H - 20, W - 340:W - 20] = inset
        cv2.rectangle(frame, (W - 341, H - 261), (W - 19, H - 19), (255, 255, 255), 1)
        cv2.putText(frame, "head camera", (W - 335, H - 268), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        col = STATE_COLOUR[cmd.state]
        cv2.putText(frame, cmd.state.value.upper(), (24, 58), cv2.FONT_HERSHEY_SIMPLEX, 1.5, col, 3, cv2.LINE_AA)
        cv2.putText(frame, caption(t), (24, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
        # light meter
        cv2.putText(frame, "light", (24, H - 34), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.rectangle(frame, (95, H - 52), (295, H - 30), (255, 255, 255), 1)
        cv2.rectangle(frame, (96, H - 51), (96 + int(198 * cmd.light), H - 31), (120, 230, 255), -1)
        if t < pressed_until:
            cv2.rectangle(frame, (W - 170, 24), (W - 24, 74), (40, 40, 40), -1)
            cv2.putText(frame, f"[{last_key}]", (W - 150, 62), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)
        if fast:
            cv2.putText(frame, "4x speed", (W - 180, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2, cv2.LINE_AA)
        cv2.putText(frame, f"t = {t:4.1f} s", (24, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1, cv2.LINE_AA)
        writer.write(frame)
    writer.release()
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
