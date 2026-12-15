"""Scan the room without the viewer: the lamp turns a slow full circle, its depth camera records
the surroundings, and a 3D workspace map is built and saved. Optionally records a video.

    python scripts/demo/run_scan.py                                  # desk scene, map only
    python scripts/demo/run_scan.py --video results/videos/scan_demo.mp4
    python scripts/demo/run_scan.py --scene plain                    # the lamp alone on the desk
    python scripts/demo/run_scan.py --check-pose 0.2 -0.475 1.4 0.916 0.11   # is this pose safe in the map?

Output: results/scans/scan_<time>/ with
    map.npz       the voxel grid (2 cm): -1 unknown, 0 free, 1 obstacle, 2 desk surface
    points.ply    the point cloud (open in MeshLab, CloudCompare or Blender)
    topdown.png   the map seen from above, with the lamp's reach circle
    frames.npz    every raw depth frame with its camera pose (to rebuild the map differently later)

Use the map in code:
    from jerry.perception.workspace_map import WorkspaceMap, RobotSampler
    wm = WorkspaceMap.load("results/scans/scan_.../map.npz")
    safe, info = wm.pose_is_safe(RobotSampler(model), q, margin=0.02)
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

if sys.platform == "darwin":
    os.environ.setdefault("MUJOCO_GL", "cgl")

import cv2
import mujoco
import numpy as np

from jerry import MODEL_XML
from jerry.behavior.sleep import POSE_ACTIVE, State
from jerry.envs.gaze_env import JerryGazeEnv
from jerry.perception.workspace_map import (ROBOT_BODIES, RobotSampler, ScanRecorder, backproject,
                                           save_scan)
from jerry.runtime.live import LampRuntime

SCENES = {"plain": None, "desk": "scene_desk.xml"}
W, H = 1280, 720


def topdown_canvas(size=360, extent=1.0):
    img = np.full((size, size, 3), 40, np.uint8)
    s = size / (2 * extent)
    to_px = lambda x, y: (int((x + extent) * s), int(size - (y + extent) * s))
    return img, to_px, s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", choices=list(SCENES), default="desk")
    ap.add_argument("--out", default=None, help="output folder (default results/scans/scan_<time>)")
    ap.add_argument("--video", default=None, help="also record a video of the scan to this .mp4")
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--check-pose", type=float, nargs=5, metavar=("J1", "J2", "J3", "J4", "J5"),
                    help="after the scan, check whether this pose (radians) is clear of obstacles")
    args = ap.parse_args()

    xml = str(MODEL_XML.parent / SCENES[args.scene]) if SCENES[args.scene] else None
    env = JerryGazeEnv(xml_path=xml)
    env.reset(seed=0, options={"target_mode": "still"})
    m, d = env.m, env.d
    key = m.key("active")
    d.qpos[:] = key.qpos
    d.ctrl[env.act] = key.qpos[env.qadr]
    d.mocap_pos[0] = [0.62, 0.0, 0.42]          # the user's head, in front of the lamp
    mujoco.mj_forward(m, d)
    rt = LampRuntime(env)
    rt.reset(d.time)
    rt.press("scan")
    rec = ScanRecorder(m, d)

    writer = view = cam = None
    if args.video:
        Path(args.video).parent.mkdir(parents=True, exist_ok=True)
        view = mujoco.Renderer(m, H, 860)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [0.0, 0.0, 0.18]
        cam.distance, cam.azimuth, cam.elevation = 2.0, 135, -38
        writer = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                                   "-s", f"{W}x{H}", "-r", str(args.fps), "-i", "-", "-c:v", "libx264",
                                   "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p", args.video],
                                  stdin=subprocess.PIPE)
        canvas, to_px, s = topdown_canvas()
        robot = {m.body(b).id for b in ROBOT_BODIES}
        target_body = m.body("target").id
        desk_geom = m.geom("desk").id

    frame_dt, next_frame, t_end, done_at = 1.0 / args.fps, 0.0, None, None
    contacts = 0
    t0 = time.time()
    while True:
        cmd = rt.control(d.time)
        finished = rt.ctl.scan_finished
        for _ in range(env.frame_skip):
            mujoco.mj_step(m, d)
        contacts = max(contacts, sum(1 for c in d.contact[:d.ncon]
                                     if m.body(m.geom_bodyid[c.geom1]).name != "target"
                                     and m.body(m.geom_bodyid[c.geom2]).name != "target"))
        new = rt.ctl.scanning_turn(d.time) and rec.capture(d.time)
        if writer and new:                                  # paint the new points onto the top-down map
            fr = rec.frames[-1]
            pts = backproject(fr["depth"], rec.fovy, fr["pos"], fr["mat"])
            body = np.where(fr["geom"] >= 0, m.geom_bodyid[np.clip(fr["geom"], 0, None)], -1)
            ok = (fr["geom"] >= 0) & (fr["depth"] < 1.5) & ~np.isin(body, list(robot)) & (body != target_body)
            desk = ok & (fr["geom"] == desk_geom)
            for mask, colour in ((desk, None), (ok & ~desk, "h")):
                p = pts[mask][::3]
                for x, y, z in p:
                    u, v = to_px(x, y)
                    if 0 <= u < canvas.shape[1] and 0 <= v < canvas.shape[0]:
                        if colour is None:
                            if canvas[v, u, 0] == 40:
                                canvas[v, u] = (150, 190, 215)
                        else:
                            hcol = cv2.applyColorMap(np.uint8([[min(255, int(255 * z / 0.6))]]), cv2.COLORMAP_TURBO)[0, 0]
                            cv2.circle(canvas, (u, v), 1, tuple(int(c) for c in hcol), -1)
        if writer and d.time >= next_frame:
            next_frame += frame_dt
            view.update_scene(d, camera=cam)
            img = cv2.cvtColor(view.render(), cv2.COLOR_RGB2BGR)
            frame = np.zeros((H, W, 3), np.uint8)
            frame[:, :860] = img
            if rec.frames:
                dep = rec.frames[-1]["depth"]
                dn = np.clip((dep - 0.05) / 1.5, 0, 1)
                dimg = cv2.applyColorMap((255 * (1 - dn)).astype(np.uint8), cv2.COLORMAP_TURBO)
                frame[30:30 + 300, 880:1280 - 20] = cv2.resize(dimg, (380, 300), interpolation=cv2.INTER_NEAREST)
            td = canvas.copy()
            cv2.circle(td, to_px(0, 0), int(0.55 * s), (255, 255, 255), 1, cv2.LINE_AA)
            yaw = d.qpos[env.qadr[0]]
            cv2.arrowedLine(td, to_px(0, 0), to_px(0.25 * np.cos(yaw), 0.25 * np.sin(yaw)), (255, 255, 255), 2, tipLength=0.3)
            frame[350:350 + 360, 890:890 + 360] = td
            put = lambda txt, xy, sc=0.6: cv2.putText(frame, txt, xy, cv2.FONT_HERSHEY_SIMPLEX, sc, (255, 255, 255), 1, cv2.LINE_AA)
            put("depth camera (what the lamp sees)", (880, 22), 0.55)
            put("map from above (builds as it turns)", (880, 345), 0.55)
            state = cmd.state.value if cmd.state != State.AWAKE or done_at is None else "awake - scan done"
            turned = np.degrees(d.qpos[env.qadr[0]] - POSE_ACTIVE[0]) % 360 if rt.ctl.scanning_turn(d.time) else None
            put(f"JERRY scan   t = {d.time:5.1f} s   state: {state}", (20, 34), 0.75)
            if turned is not None:
                put(f"turned {turned:5.1f} deg   frames {len(rec.frames)}", (20, 66))
            writer.stdin.write(frame.tobytes())
        if finished:
            done_at = d.time
        if done_at is not None and d.time > done_at + 2.0:
            break
        if d.time > 60:
            raise RuntimeError("scan did not finish")
    sim_time = time.time() - t0

    out_dir = Path(args.out) if args.out else Path("results/scans") / time.strftime("scan_%Y%m%d-%H%M%S")
    t1 = time.time()
    out, wm = save_scan(rec, out_dir)
    rec.close()
    c = wm.counts()
    print(f"Scan: {len(rec.frames)} depth frames over a full turn, {sim_time:.1f} s to simulate, "
          f"robot contacts with objects during the scan: {contacts}")
    print(f"Map: {c['occupied']} obstacle voxels, {c['desk']} desk, {c['free']} free, {c['unknown']} unknown "
          f"(2 cm voxels, built in {time.time() - t1:.1f} s)")
    print(f"Saved to {out}/  (map.npz, points.ply, topdown.png, frames.npz)")
    rs = RobotSampler(m)
    for name, q in (("active pose", POSE_ACTIVE), ("your pose", args.check_pose)):
        if q is not None:
            safe, info = wm.pose_is_safe(rs, np.array(q), margin=0.02)
            print(f"{name} {np.round(q, 3).tolist()}: {'SAFE' if safe else 'NOT SAFE'} with a 2 cm margin  {info}")

    if writer:
        final = cv2.resize(wm.topdown_image(), (H, H), interpolation=cv2.INTER_NEAREST)
        frame = np.zeros((H, W, 3), np.uint8)
        frame[:, (W - H) // 2:(W + H) // 2] = final
        for i, line in enumerate(("final workspace map", "2 cm voxels", "", "white circle:", "arm's reach")):
            cv2.putText(frame, line, (16, 40 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
        for _ in range(4 * args.fps):
            writer.stdin.write(frame.tobytes())
        writer.stdin.close()
        writer.wait()
        view.close()
        print(f"Video: {args.video}")


if __name__ == "__main__":
    main()
