"""JERRY live: the interactive MuJoCo viewer with the head's sensor feeds drawn inside it.

Everything comes from ONE simulation. Move the lamp with the Control sliders, drag the
user's head (the peach sphere) with the mouse, and the RGB, depth, IR and lidar panels
along the bottom of the 3D view update live, with telemetry in the top-right corner.

  Move a joint        Control panel (right) sliders a1..a5
  Brightness          Control panel slider 'lamp_brightness' (0 = off, 1 = full)
  Move the head/target  double-click the sphere, then Ctrl + right-drag (moves it sideways)
                        or Ctrl + left-drag (rotates); it stays where you leave it
  Load a pose         left panel > Simulation > Key, pick a pose, press Load key
  Tracking            Enter toggles it. With --policy: Enter pauses the trained policy (the lamp holds
                      still and the joint sliders move it) and Enter again resumes it. Without a
                      policy: --track or Enter turns on a simple camera tracker (head pan + pitch).
  Sleep / wake        F8 falls asleep (about 10 s), F9 wakes up (slow 5 s if asleep, fast if still dozing off);
                      it also dozes off by itself after 30 s with no activity at all (no key, no slider,
                      no camera move, target still). Moving any Control slider (joints, brightness)
                      or pressing F9 wakes it, also halfway through falling asleep.
  Moods               The 'mood' row shows what the lamp is actually doing right now: the policy's
                      mood while awake, and 'sleepy (falling asleep)', 'asleep', 'waking up' or
                      'scanning' while a behaviour runs.
  Scan                F10: the lamp rises, turns a slow full circle (about 40 s) while its depth camera
                      scans the room, then builds a 3D map of what is around it. Saved to
                      results/scans/scan_<time>/ (map.npz, points.ply, topdown.png, frames.npz).
                      Best with --scene desk (a desk with a book, mug, monitor, plant and laptop).
                      F9 during a scan stops it.
                      (On a Mac keyboard hold fn for F8, F9, F10.)

Run (macOS needs mjpython for this kind of viewer):
    mjpython scripts/demo/view_live.py              # still target, tracking off: you drive the lamp
    mjpython scripts/demo/view_live.py --track      # head follows the target
    mjpython scripts/demo/view_live.py --track --moving   # target moves on its own and the head follows
    mjpython scripts/demo/view_live.py --scene desk --policy models/layer2_moods   # the main demo
    mjpython scripts/demo/view_live.py --policy models/layer1_gaze    # Layer 1 policy (leans back, very precise)
    mjpython scripts/demo/view_live.py --jacobian --moving           # Jacobian baseline, to compare
    mjpython scripts/demo/view_live.py --policy runs/<your run>      # any run you trained yourself
    # Layer 1 for 'awake' tracking, plus curious and sleepy from Layer 2:
    mjpython scripts/demo/view_live.py --policy models/layer1_gaze --moods-from models/layer2_moods

Run from the repo root after `pip install -e .`.
"""
import argparse
import os
import sys
import threading
import time

if sys.platform == "darwin":
    os.environ.setdefault("MUJOCO_GL", "cgl")   # off-screen renders without a window

import cv2
import numpy as np
import mujoco
import mujoco.viewer

from jerry.sim.sensors import (Lamp, detect, panel_lidar, target_path, label,
                              DEPTH_NEAR, DEPTH_FAR, TW, TH, WHITE, GREEN)

KEY_ENTER = 257          # GLFW key codes; [ ] and - = are already used by the viewer
KEY_F8, KEY_F9, KEY_F10 = 297, 298, 299
SCENES = {"plain": None, "desk": "scene_desk.xml"}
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
    ap.add_argument("--policy", metavar="DIR", help="drive the lamp with a trained policy (models/... or runs/...)")
    ap.add_argument("--jacobian", action="store_true",
                    help="drive the lamp with the Jacobian baseline controller (no learning), to compare")
    ap.add_argument("--moods-from", metavar="RUN_DIR", action="append", default=[],
                    help="add the moods of another trained run that --policy does not have (repeatable)")
    ap.add_argument("--scene", choices=list(SCENES), default="plain",
                    help="plain: lamp on an empty desk; desk: desk with objects to scan (F10)")
    args = ap.parse_args()

    from pathlib import Path
    from jerry import MODEL_XML
    from jerry.behavior.sleep import State
    from jerry.controllers.jacobian import JacobianTracker
    from jerry.perception.workspace_map import ScanRecorder, save_scan
    from jerry.envs.gaze_env import JerryGazeEnv
    from jerry.envs.mood_env import JerryMoodEnv
    from jerry.runtime.live import LampRuntime
    from jerry.utils.config import load_config
    from jerry.utils.policy import TrainedPolicy

    xml_path = str(MODEL_XML.parent / SCENES[args.scene]) if SCENES[args.scene] else None
    def build(run_dir):
        run_cfg = load_config(Path(run_dir) / "config.yaml")["env"]
        env_cls = JerryMoodEnv if "Mood" in run_cfg["id"] else JerryGazeEnv
        return env_cls(**{**run_cfg.get("kwargs", {}), "xml_path": xml_path}), TrainedPolicy(run_dir)

    policy = None
    if args.policy:
        env, policy = build(args.policy)
        args.track = True           # Enter pauses/resumes the policy (starts tracking)
        print(f"Policy: {policy.model_path}")
    else:
        env = JerryGazeEnv(xml_path=xml_path)
    if args.jacobian:
        if args.policy:
            sys.exit("use either --policy or --jacobian")
        policy = JacobianTracker(env)    # same action interface and motor limits as a policy
        args.track = True
        print("Controller: Jacobian baseline (resolved-rate look-at, no learning)")
    env.reset(seed=0, options={"target_mode": "still"})
    key = env.m.key("active")                       # start in the designed active pose
    env.d.qpos[:] = key.qpos
    env.d.ctrl[env.act] = key.qpos[env.qadr]
    mujoco.mj_forward(env.m, env.d)
    lamp = Lamp(env.m, env.d)
    m, d = lamp.m, lamp.d
    runtime = LampRuntime(env, policy)
    for run_dir in args.moods_from:
        if policy is None:
            sys.exit("--moods-from needs --policy too")
        env2, pol2 = build(run_dir)
        env2.reset(seed=0, options={"target_mode": "still"})
        added = runtime.add_mood_policy(env2, pol2)
        print(f"Moods from {run_dir}: {', '.join(added) or 'none new'}")
    runtime.set_mood(runtime.mood)
    runtime.reset(d.time)
    if len(runtime.moods) > 1:
        print(f"Moods available: {', '.join(runtime.moods)}.")
    print("Enter: pause/resume tracking   F8: fall asleep   F9: wake up   F10: scan the room   "
          "(dozes off after 30 s with no activity)")
    last_cam = None
    state = {"track": args.track, "scan": "", "mood": runtime.mood}
    scan = {"rec": None}

    def on_key(key):
        if key == KEY_ENTER:
            state["track"] = not state["track"]
            runtime.tracking = state["track"]      # with a policy: pause it / let it track again
        elif key == KEY_F8:
            runtime.press("sleep")
        elif key == KEY_F9:
            runtime.press("wake")
        elif key == KEY_F10:
            runtime.press("scan")

    def mood_now(st):
        """What the lamp is actually doing right now, for the 'mood' row."""
        if st == State.AWAKE:
            return runtime.mood + ("" if runtime.tracking else "  (tracking paused)")
        return {State.FALLING_ASLEEP: "sleepy  (falling asleep)", State.ASLEEP: "asleep",
                State.WAKING_SLOW: "waking up", State.WAKING_FAST: "waking up",
                State.SCANNING: "scanning"}.get(st, st.value)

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
                cam_now = np.r_[viewer.cam.lookat, viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation]
                if last_cam is not None and np.abs(cam_now - last_cam).max() > 1e-4:
                    runtime.ctl.note_activity(d.time)   # moving the view keeps it awake (does not wake it)
                last_cam = cam_now
                cmd = runtime.control(d.time)         # sleep/wake behaviour, then the policy if awake
                state["behaviour"] = cmd.state.value
                state["mood"] = mood_now(cmd.state)   # updated every control step
                if cmd.state == State.SCANNING and scan["rec"] is None:
                    scan["rec"] = ScanRecorder(m, d)
                    state["scan"] = "scanning..."
                if scan["rec"] is not None and runtime.ctl.scanning_turn(d.time):
                    scan["rec"].capture(d.time)       # 160x120 depth + segmentation, 10 per second
                    state["scan"] = f"scanning... {len(scan['rec'].frames)} frames"
                scan_done = runtime.ctl.scan_finished
                if scan["rec"] is not None and cmd.state not in (State.SCANNING,) and not scan_done:
                    scan["rec"].close(); scan["rec"] = None; state["scan"] = "stopped"
                for _ in range(steps_per_sync):
                    mujoco.mj_step(m, d)
            viewer.sync()
            if scan["rec"] is not None and scan_done:
                rec, scan["rec"] = scan["rec"], None
                rec.close()
                out_dir = Path("results/scans") / time.strftime("scan_%Y%m%d-%H%M%S")
                state["scan"] = "building the map..."

                def build(rec=rec, out_dir=out_dir):  # in the background so the viewer keeps running
                    out, wm = save_scan(rec, out_dir)
                    c = wm.counts()
                    state["scan"] = f"saved {out}"
                    print(f"Scan saved to {out}: {len(rec.frames)} frames, {c['occupied']} obstacle voxels, "
                          f"{c['free']} free, {c['unknown']} unknown (2 cm voxels). Open topdown.png or points.ply.")
                threading.Thread(target=build, daemon=True).start()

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
                if hit and state["track"] and policy is None and runtime.ctl.state == State.AWAKE:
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
                                          "brightness", "tracking", "state"] + ["mood"]
                                 + (["scan"] if state["scan"] else []))
                right = "\n".join([f"{a:6.1f} deg {t:6.3f} Nm" for a, t in zip(q, tau)] +
                                  ["", f"{gaze_err:.1f} deg", f"{surface:.2f} m", f"{sensed:.2f} m",
                                   f"{bright:.2f}", "ON (Enter)" if state["track"] else "off (Enter)",
                                   f"{state.get('behaviour', 'awake')}  (F8 sleep, F9 wake, F10 scan)"]
                                  + [state["mood"]]
                                  + ([state["scan"]] if state["scan"] else []))
                viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_TOPRIGHT,
                                  left, right))

            time.sleep(max(0.0, steps_per_sync * m.opt.timestep - (time.time() - t0)))


if __name__ == "__main__":
    main()
