"""Head sensors for JERRY (RGB, depth, simulated IR + dots, simulated lidar) and a live dashboard.

Run the dashboard with:  python scripts/demo/sensor_dashboard.py

Panels
  1. Scene        3D view of the lamp and the user's head (three_quarter camera)
  2. RGB camera   rgb_cam, with target detection, centre crosshair and gaze error
  3. Depth        ir_cam rendered as depth, colour-mapped, with distance at the target
  4. IR + dots    simulated IR image: flood-lit grey image plus the dot projector's pattern
                  (dots fade with distance, like a real structured-light sensor)
  5. Lidar        simulated 2D scan from the sensor window: 121 rays over +/-60 deg, 2 m range,
                  drawn top-down in the head's frame (MuJoCo ray casts; the lamp has no real lidar)
  6. Telemetry    joint angles and torques, gaze error, target distance (true vs sensed), brightness

Keys (click the dashboard window first)
  t  tracking on/off (head pan + pitch follow the target)
  ]  brighter     [  dimmer
  m  target moving / still
  space  pause     q  quit

Headless test:   python scripts/demo/sensor_dashboard.py --save 60   (writes dashboard_###.png)
"""
import argparse
import os
import time

import cv2
import numpy as np
import mujoco

from jerry import MODEL_XML
XML = str(MODEL_XML)
TW, TH = 480, 360                # panel size
LIDAR_RAYS, LIDAR_FOV, LIDAR_RANGE = 121, np.radians(120), 2.0
DEPTH_NEAR, DEPTH_FAR = 0.1, 1.5
GREEN, WHITE, GREY = (0, 255, 0), (255, 255, 255), (150, 150, 150)


def target_path(t):
    """Figure-of-eight path for the user's head, about 0.6 m in front of the lamp."""
    return np.array([0.6, 0.25 * np.sin(0.5 * t), 0.36 + 0.08 * np.sin(1.0 * t)])


def detect(rgb):
    """Placeholder detector: find the peach-coloured target. Returns (cx, cy, r) or None."""
    r, g, b = (rgb[..., i].astype(np.int16) for i in range(3))
    mask = (r > 180) & (r - b > 40) & (g > 110) & (r > g)
    ys, xs = np.nonzero(mask)
    if len(xs) < 30:
        return None
    return xs.mean(), ys.mean(), np.sqrt(len(xs) / np.pi)


def label(img, text, sub=None):
    cv2.rectangle(img, (0, 0), (TW, 26), (0, 0, 0), -1)
    cv2.putText(img, text, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1, cv2.LINE_AA)
    if sub:
        cv2.putText(img, sub, (8, TH - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, GREEN, 1, cv2.LINE_AA)
    return img


class Lamp:
    def __init__(self, m=None, d=None):
        """Use an existing model/data (e.g. from JerryGazeEnv) or load a fresh one in the 'sketch' pose."""
        if m is None:
            m = mujoco.MjModel.from_xml_path(XML)
            d = mujoco.MjData(m)
            mujoco.mj_resetDataKeyframe(m, d, m.key("sketch").id)
        self.m, self.d = m, d
        self.pan, self.pitch = m.actuator("a5_head_pan").id, m.actuator("a4_head_pitch").id
        self.bright = m.actuator("lamp_brightness").id
        self.lo, self.hi = m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1]
        self.face, self.light = m.material("face").id, m.light("lamp_light").id
        self.face_on = m.mat_rgba[self.face, :3].copy()
        self.face_off = np.array([0.55, 0.56, 0.55])
        self.base_diffuse = m.light_diffuse[self.light].copy()
        self.shade_body = m.body("shade").id
        self.n_joints = 5
        self.rend = mujoco.Renderer(m, TH, TW)
        self.depth_rend = mujoco.Renderer(m, TH, TW)
        self.depth_rend.enable_depth_rendering()
        rng = np.random.default_rng(0)
        self.dots = (rng.random((TH, TW)) > 0.985).astype(np.float32)   # projector pattern
        self.dots = cv2.dilate(self.dots, np.ones((2, 2), np.uint8))
        self.apply_brightness()

    def apply_brightness(self):
        b = float(np.clip(self.d.ctrl[self.bright], 0, 1))
        self.m.mat_emission[self.face] = 0.05 + 0.95 * b
        self.m.mat_rgba[self.face, :3] = self.face_off + (self.face_on - self.face_off) * b
        self.m.light_diffuse[self.light] = self.base_diffuse * b
        self.m.light_active[self.light] = b > 0.01

    def lidar(self):
        """Fan of rays in the head's horizontal plane. Returns angles, ranges (nan = no hit), hit geom ids."""
        m, d = self.m, self.d
        site = d.site("gaze")
        R = site.xmat.reshape(3, 3)
        fwd, left = R[:, 2], R[:, 1]                       # shade frame: +z gaze, +y lamp's left
        origin = site.xpos + 0.002 * fwd
        groups = np.array([1, 0, 1, 1, 1, 1], np.uint8)    # skip group 1 (visual-only parts)
        angles = np.linspace(-LIDAR_FOV / 2, LIDAR_FOV / 2, LIDAR_RAYS)
        ranges = np.full(LIDAR_RAYS, np.nan)
        hits = np.full(LIDAR_RAYS, -1)
        gid = np.zeros(1, np.int32)
        for i, a in enumerate(angles):
            vec = np.cos(a) * fwd + np.sin(a) * left
            dist = mujoco.mj_ray(m, d, origin, vec, groups, 1, self.shade_body, gid)
            if 0 <= dist <= LIDAR_RANGE:
                ranges[i], hits[i] = dist, gid[0]
        return angles, ranges, hits


def panel_lidar(lamp, angles, ranges, hits):
    img = np.zeros((TH, TW, 3), np.uint8)
    cx, cy, scale = TW // 2, TH - 30, (TH - 60) / LIDAR_RANGE
    for rr in (0.5, 1.0, 1.5, 2.0):                        # range rings
        cv2.ellipse(img, (cx, cy), (int(rr * scale), int(rr * scale)), 0, 210, 330, (60, 60, 60), 1, cv2.LINE_AA)
        cv2.putText(img, f"{rr:.1f} m", (cx + 4, cy - int(rr * scale) - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.35, GREY, 1)
    tgt = lamp.m.geom("target_head").id
    for a, r, g in zip(angles, ranges, hits):
        end_r = r if np.isfinite(r) else LIDAR_RANGE
        x, y = int(cx - np.sin(a) * end_r * scale), int(cy - np.cos(a) * end_r * scale)
        cv2.line(img, (cx, cy), (x, y), (40, 40, 40), 1)
        if np.isfinite(r):
            cv2.circle(img, (x, y), 2, (0, 140, 255) if g == tgt else GREEN, -1, cv2.LINE_AA)
    cv2.circle(img, (cx, cy), 5, WHITE, -1)
    n_hit = int(np.isfinite(ranges).sum())
    n_tgt = int((hits == tgt).sum())
    near = np.nanmin(ranges) if n_hit else float("nan")
    return label(img, "Lidar (simulated, top-down, head frame)",
                 f"{n_hit}/{LIDAR_RAYS} hits  target rays {n_tgt}  nearest {near:.2f} m")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", type=int, default=0, help="save N dashboard frames as PNG, no window")
    ap.add_argument("--no-track", action="store_true", help="start with tracking off")
    args = ap.parse_args()

    lamp = Lamp()
    m, d = lamp.m, lamp.d
    tracking, moving, paused = not args.no_track, True, False
    steps = int((1 / 30) / m.opt.timestep)
    frame, fps, t_last = 0, 0.0, time.time()

    while True:
        if not paused:
            if moving:
                d.mocap_pos[0] = target_path(d.time)
            for _ in range(steps):
                mujoco.mj_step(m, d)
        lamp.apply_brightness()

        # Panels 1-2: scene and RGB camera
        lamp.rend.update_scene(d, camera="three_quarter"); scene = lamp.rend.render().copy()
        lamp.rend.update_scene(d, camera="rgb_cam"); rgb = lamp.rend.render().copy()
        lamp.depth_rend.update_scene(d, camera="ir_cam"); depth = lamp.depth_rend.render()

        hit = detect(rgb)
        if hit and tracking and not paused:
            ex, ey = (hit[0] - TW / 2) / (TW / 2), (hit[1] - TH / 2) / (TH / 2)
            d.ctrl[lamp.pan] = np.clip(d.ctrl[lamp.pan] - 0.15 * ex, lamp.lo[lamp.pan], lamp.hi[lamp.pan])
            d.ctrl[lamp.pitch] = np.clip(d.ctrl[lamp.pitch] - 0.12 * ey, lamp.lo[lamp.pitch], lamp.hi[lamp.pitch])

        # Gaze error: angle between where the head looks and where the target is
        site = d.site("gaze")
        to_t = d.mocap_pos[0] - site.xpos
        true_dist = np.linalg.norm(to_t)
        true_surface = true_dist - m.geom_size[m.geom("target_head").id, 0]   # sensors see the surface
        gaze_err = np.degrees(np.arccos(np.clip(site.xmat.reshape(3, 3)[:, 2] @ to_t / true_dist, -1, 1)))

        rgb_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        cv2.drawMarker(rgb_bgr, (TW // 2, TH // 2), WHITE, cv2.MARKER_CROSS, 18, 1)
        sensed = float("nan")
        if hit:
            cv2.circle(rgb_bgr, (int(hit[0]), int(hit[1])), int(hit[2]), GREEN, 2, cv2.LINE_AA)
            sensed = float(depth[int(hit[1]), int(hit[0])])
        p_rgb = label(rgb_bgr, "RGB camera (rgb_cam)",
                      f"target at ({hit[0]:.0f}, {hit[1]:.0f}) px" if hit else "no target")

        # Panel 3: depth
        dn = np.clip((depth - DEPTH_NEAR) / (DEPTH_FAR - DEPTH_NEAR), 0, 1)
        p_depth = cv2.applyColorMap((255 * (1 - dn)).astype(np.uint8), cv2.COLORMAP_TURBO)
        if hit:
            cv2.circle(p_depth, (int(hit[0]), int(hit[1])), 4, WHITE, -1)
        p_depth = label(p_depth, "Depth (ir_cam)", f"target {sensed:.2f} m" if hit else "")

        # Panel 4: simulated IR with projected dots (brighter when near, fades with distance squared)
        lum = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
        dot_strength = np.clip(0.08 / np.maximum(depth, 0.05) ** 2, 0, 1)
        ir = np.clip(0.55 * lum + lamp.dots * dot_strength, 0, 1)
        p_ir = label(cv2.cvtColor((255 * ir).astype(np.uint8), cv2.COLOR_GRAY2BGR),
                     "IR + dot projector (simulated)", "flood illuminator + structured light")

        # Panel 5: lidar
        p_lidar = panel_lidar(lamp, *lamp.lidar())

        # Panel 6: telemetry
        p_tel = np.zeros((TH, TW, 3), np.uint8)
        names = ["J1 base yaw", "J2 shoulder", "J3 elbow", "J4 head pitch", "J5 head pan"]
        y = 50
        cv2.putText(p_tel, "joint        angle    torque", (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, GREY, 1); y += 24
        for i, n in enumerate(names):
            cv2.putText(p_tel, f"{n:<13} {np.degrees(d.qpos[i]):7.1f} deg  {d.actuator_force[i]:6.3f} Nm",
                        (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1, cv2.LINE_AA); y += 22
        y += 10
        rows = [f"gaze error      {gaze_err:6.1f} deg",
                f"target dist     {true_surface:6.2f} m true / {sensed:.2f} m sensed",
                f"brightness      {d.ctrl[lamp.bright]:6.2f}",
                f"tracking {'ON' if tracking else 'off'}   target {'moving' if moving else 'still'}"
                f"   {'PAUSED' if paused else ''}",
                f"sim time {d.time:6.1f} s   {fps:4.1f} fps"]
        for row in rows:
            cv2.putText(p_tel, row, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, GREEN, 1, cv2.LINE_AA); y += 24
        p_tel = label(p_tel, "Telemetry", "t track  [ ] brightness  m move  space pause  q quit")

        p_scene = label(cv2.cvtColor(scene, cv2.COLOR_RGB2BGR), "Scene (three_quarter camera)")
        dash = np.vstack([np.hstack([p_scene, p_rgb, p_depth]), np.hstack([p_ir, p_lidar, p_tel])])
        cv2.line(dash, (0, TH), (3 * TW, TH), (80, 80, 80), 1)
        for k in (1, 2):
            cv2.line(dash, (k * TW, 0), (k * TW, 2 * TH), (80, 80, 80), 1)

        now = time.time(); fps = 0.9 * fps + 0.1 / max(now - t_last, 1e-6); t_last = now
        if args.save:
            cv2.imwrite(f"dashboard_{frame:03d}.png", dash)
            print(f"frame {frame}: gaze error {gaze_err:.1f} deg, target {sensed:.2f} m sensed / {true_surface:.2f} m true")
            frame += 1
            if frame >= args.save:
                break
            continue

        cv2.imshow("JERRY sensor dashboard", dash)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("t"):
            tracking = not tracking
        elif key == ord("m"):
            moving = not moving
        elif key == ord(" "):
            paused = not paused
        elif key == ord("]"):
            d.ctrl[lamp.bright] = min(1.0, d.ctrl[lamp.bright] + 0.1)
        elif key == ord("["):
            d.ctrl[lamp.bright] = max(0.0, d.ctrl[lamp.bright] - 0.1)
        time.sleep(max(0.0, 1 / 30 - (time.time() - now)))
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
