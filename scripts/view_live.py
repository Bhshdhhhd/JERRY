"""DUMe live: the interactive MuJoCo viewer with the head's sensor feeds drawn inside it.

Everything comes from ONE simulation. Move the lamp with the Control sliders, drag the
user's head (the peach sphere) with the mouse, and the RGB, depth, IR and lidar panels
along the bottom of the 3D view update live, with telemetry in the top-right corner.

  Move a joint        Control panel (right) sliders a1..a5
  Brightness          Control panel slider 'lamp_brightness' (0 = off, 1 = full)
  Move the head/target  double-click the sphere, then Ctrl + right-drag (moves it sideways)
                        or Ctrl + left-drag (rotates); it stays where you leave it
  Load a pose         left panel > Simulation > Key, pick a pose, press Load key
  Tracking            start with --track, or press Enter in the viewer to toggle it
                      (head pan + pitch follow the target)
  Sleep / wake        F8 falls asleep (3 s), F9 wakes up (slow 5 s if asleep, fast if still dozing off);
                      it also dozes off after 10 s with no movement, and then wakes when you move

Run (macOS needs mjpython for this kind of viewer):
    mjpython scripts/view_live.py              # still target, tracking off: you drive the lamp
    mjpython scripts/view_live.py --track      # head follows the target
    mjpython scripts/view_live.py --track --moving   # target moves on its own and the head follows
    mjpython scripts/view_live.py --policy runs/layer1_gaze_...   # the trained RL policy drives the lamp
    mjpython scripts/view_live.py --policy runs/layer2_moods_...  # mood policy; switch with the mood_select slider

Run from the repo root after `pip install -e .`.
"""
import argparse
import os
import sys
import time

if sys.platform == "darwin":
    os.environ.setdefault("MUJOCO_GL", "cgl")   # off-screen renders without a window

import cv2
import numpy as np
import mujoco
import mujoco.viewer

from dume.sim.sensors import (Lamp, detect, panel_lidar, target_path, label,
                              DEPTH_NEAR, DEPTH_FAR, TW, TH, WHITE, GREEN)

KEY_ENTER = 257          # GLFW key codes; [ ] and - = are already used by the viewer
KEY_F8, KEY_F9 = 297, 298
FEED_HZ = 20             # how often the sensor panels refresh


def render_feeds(lamp, state):
    """Render the four sensor panels at TW x TH. Must be called with the viewer lock held
    only for update_scene (copying the state); the GPU render happens outside the lock."""
    rgb = lamp.rend.render().copy()
    depth = lamp.depth_rend.render().copy()
    hit = detect(rgb)

    p_rgb = rgb.copy()
    cv2.drawMarker(p_rgb, (TW // 2, TH // 2), WHITE, cv2.MARKER_CROSS, 18, 1)
    sensed = float("nan")
    if hit:
        cv2.circle(p_rgb, (int(hit[0]), int(hit[1])), int(hit[2]), GREEN, 2, cv2.LINE_AA)
        sensed = float(depth[int(hit[1]), int(hit[0])])
    p_rgb = label(p_rgb, "RGB camera", f"target ({hit[0]:.0f}, {hit[1]:.0f}) px" if hit else "no target")

    dn = np.clip((depth - DEPTH_NEAR) / (DEPTH_FAR - DEPTH_NEAR), 0, 1)
    p_depth = cv2.cvtColor(cv2.applyColorMap((255 * (1 - dn)).astype(np.uint8), cv2.COLORMAP_TURBO),
                           cv2.COLOR_BGR2RGB)
    p_depth = label(p_depth, "Depth", f"target {sensed:.2f} m" if hit else "")

    lum = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    ir = np.clip(0.55 * lum + lamp.dots * np.clip(0.08 / np.maximum(depth, 0.05) ** 2, 0, 1), 0, 1)
    p_ir = label(cv2.cvtColor((255 * ir).astype(np.uint8), cv2.COLOR_GRAY2RGB), "IR + dots (sim)")

    p_lidar = cv2.cvtColor(panel_lidar(lamp, *state["lidar"]), cv2.COLOR_BGR2RGB)
    return [p_rgb, p_depth, p_ir, p_lidar], hit, sensed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", action="store_true", help="head follows the target")
    ap.add_argument("--moving", action="store_true", help="target moves on its own")
    ap.add_argument("--policy", metavar="RUN_DIR", help="drive the lamp with a trained policy (runs/...)")
    args = ap.parse_args()

    from pathlib import Path
    from dume.behavior.sleep import State
    from dume.envs.gaze_env import DumeGazeEnv
    from dume.envs.mood_env import DumeMoodEnv
    from dume.envs.rewards.style import MOODS
    from dume.runtime.live import LampRuntime
    from dume.utils.config import load_config
    from dume.utils.policy import TrainedPolicy

    policy = None
    if args.policy:
        run_cfg = load_config(Path(args.policy) / "config.yaml")["env"]
        env_cls = DumeMoodEnv if run_cfg["id"] == "DumeMood-v0" else DumeGazeEnv
        env = env_cls(**run_cfg.get("kwargs", {}))
        policy = TrainedPolicy(args.policy)
        args.track = False          # the policy does the tracking, not the pixel controller
        print(f"Policy: {policy.model_path}")
    else:
        env = DumeGazeEnv()
    env.reset(seed=0, options={"target_mode": "still"})
    key = env.m.key("active")                       # start in the designed active pose
    env.d.qpos[:] = key.qpos
    env.d.ctrl[env.act] = key.qpos[env.qadr]
    mujoco.mj_forward(env.m, env.d)
    lamp = Lamp(env.m, env.d)
    m, d = lamp.m, lamp.d
    runtime = LampRuntime(env, policy)
    runtime.reset(d.time)
    mood_id = m.actuator("mood_select").id
    has_moods = hasattr(env, "set_mood")
    if has_moods:
        d.ctrl[mood_id] = MOODS.index(env.mood)
        print(f"Moods in this policy: {', '.join(env.moods)}. mood_select slider: "
              "0 curious, 1 shy, 2 excited, 3 sleepy, 4 awake.")
    print("F8: fall asleep   F9: wake up   (it also dozes off after 10 s with no movement)")
    state = {"track": args.track}

    def on_key(key):
        if key == KEY_ENTER:
            state["track"] = not state["track"]
        elif key == KEY_F8:
            runtime.press("sleep")
        elif key == KEY_F9:
            runtime.press("wake")

    with mujoco.viewer.launch_passive(m, d, key_callback=on_key) as viewer:
        with viewer.lock():                           # start framed on the lamp and the target
            viewer.cam.lookat[:] = [0.25, 0.0, 0.25]
            viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 1.1, 140, -15
        next_feed = 0.0
        steps_per_sync = env.frame_skip                # one control step (20 ms) per viewer update
        while viewer.is_running():
            t0 = time.time()
            with viewer.lock():                     # ~50-60 viewer updates per second,
                old = d.mocap_pos[0].copy()
                if args.moving:
                    d.mocap_pos[0] = target_path(d.time)
                env._target_vel = (d.mocap_pos[0] - old) / env.dt
                if has_moods:                         # Layer 2: the mood_select slider picks the mood
                    wanted = MOODS[int(round(float(np.clip(d.ctrl[mood_id], 0, len(MOODS) - 1))))]
                    state["mood"] = wanted if wanted in env.moods else f"{wanted} (not trained)"
                    if wanted in env.moods and wanted != env.mood:
                        env.set_mood(wanted)
                cmd = runtime.control(d.time)         # sleep/wake behaviour, then the policy if awake
                state["behaviour"] = cmd.state.value
                for _ in range(steps_per_sync):
                    mujoco.mj_step(m, d)
            viewer.sync()

            if time.time() >= next_feed:
                next_feed = time.time() + 1 / FEED_HZ
                # Copy the current state into the off-screen scenes while holding the lock.
                with viewer.lock():
                    lamp.rend.update_scene(d, camera="rgb_cam")
                    lamp.depth_rend.update_scene(d, camera="ir_cam")
                    state["lidar"] = lamp.lidar()
                    site = d.site("gaze")
                    to_t = d.mocap_pos[0] - site.xpos
                    dist = np.linalg.norm(to_t)
                    gaze_err = np.degrees(np.arccos(np.clip(site.xmat.reshape(3, 3)[:, 2] @ to_t / dist, -1, 1)))
                    surface = dist - m.geom_size[m.geom("target_head").id, 0]
                    q = np.degrees(d.qpos[:5]).copy()
                    tau = d.actuator_force[:5].copy()
                    bright = float(d.ctrl[lamp.bright])

                panels, hit, sensed = render_feeds(lamp, state)

                # Steer the head toward the detected target.
                if hit and state["track"] and runtime.ctl.state == State.AWAKE:
                    ex, ey = (hit[0] - TW / 2) / (TW / 2), (hit[1] - TH / 2) / (TH / 2)
                    with viewer.lock():
                        d.ctrl[lamp.pan] = np.clip(d.ctrl[lamp.pan] - 0.2 * ex, lamp.lo[lamp.pan], lamp.hi[lamp.pan])
                        d.ctrl[lamp.pitch] = np.clip(d.ctrl[lamp.pitch] - 0.16 * ey, lamp.lo[lamp.pitch], lamp.hi[lamp.pitch])

                # Lay the four panels along the bottom of the 3D view (sizes in framebuffer pixels).
                vp = viewer.viewport
                if vp is not None and vp.width > 200:
                    w = min(vp.width // 4, int(vp.height * 0.3 * TW / TH))
                    h = int(w * TH / TW)
                    rects = []
                    for k, p in enumerate(panels):
                        rect = mujoco.MjrRect(vp.left + k * w, vp.bottom, w, h)
                        rects.append((rect, cv2.resize(p, (w, h), interpolation=cv2.INTER_AREA)))
                    viewer.set_images(rects)

                names = ["J1 base yaw", "J2 shoulder", "J3 elbow", "J4 head pitch", "J5 head pan"]
                left = "\n".join(names + ["", "gaze error", "target (true)", "target (sensed)",
                                          "brightness", "tracking", "state"] + (["mood"] if "mood" in state else []))
                right = "\n".join([f"{a:6.1f} deg {t:6.3f} Nm" for a, t in zip(q, tau)] +
                                  ["", f"{gaze_err:.1f} deg", f"{surface:.2f} m", f"{sensed:.2f} m",
                                   f"{bright:.2f}", "ON (Enter)" if state["track"] else "off (Enter)",
                                   f"{state.get('behaviour', 'awake')}  (F8 sleep, F9 wake)"]
                                  + ([state["mood"]] if "mood" in state else []))
                viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_TOPRIGHT,
                                  left, right))

            time.sleep(max(0.0, steps_per_sync * m.opt.timestep - (time.time() - t0)))


if __name__ == "__main__":
    main()
