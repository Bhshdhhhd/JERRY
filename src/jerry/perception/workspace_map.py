"""Workspace mapping from a scan: what is around the lamp, and which body poses are safe.

Pipeline
  1. ScanRecorder.capture()   during the scan's 360 deg turn, renders the IR camera's depth image and a
                              segmentation image (which object each pixel shows), with the camera pose.
  2. build_map()              turns every depth pixel into a 3D point in the world (base) frame, dropping
                              pixels on the lamp itself and on the user (the target), then builds a voxel
                              occupancy grid: rays from the camera mark the space they pass through as
                              FREE, their end points as OCCUPIED (or DESK for the desk surface), and
                              everything never seen stays UNKNOWN.
  3. WorkspaceMap             saves/loads the grid and answers: is this point occupied? Is this whole body
                              pose (5 joint angles) clear of obstacles, with a safety margin?

Grid: 2 cm voxels over x, y in [-1, 1] m and z in [0, 0.8] m around the lamp's base (origin).
Outputs of save_scan(): map.npz (grid + metadata), points.ply (point cloud, open in MeshLab or
CloudCompare), topdown.png (map seen from above), frames.npz (raw depth frames + camera poses).
"""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import mujoco
import numpy as np

UNKNOWN, FREE, OCCUPIED, DESK = -1, 0, 1, 2
ROBOT_BODIES = ("plinth", "turntable", "lower_arm", "upper_arm", "neck", "head", "shade")
MOVING_BODIES = ("lower_arm", "upper_arm", "neck", "head", "shade")


# ---------------------------------------------------------------------------------------- recording
class ScanRecorder:
    """Records depth + segmentation frames from a camera, with its pose, at a fixed rate."""

    def __init__(self, m, d, camera: str = "ir_cam", width: int = 160, height: int = 120, rate_hz: float = 10.0):
        self.m, self.d, self.camera = m, d, camera
        self.cam_id = m.camera(camera).id
        self.width, self.height, self.period = width, height, 1.0 / rate_hz
        self.depth_r = mujoco.Renderer(m, height, width)
        self.depth_r.enable_depth_rendering()
        self.seg_r = mujoco.Renderer(m, height, width)
        self.seg_r.enable_segmentation_rendering()
        self.fovy = float(m.cam_fovy[self.cam_id])
        self.frames = []
        self._last = -np.inf

    def capture(self, t: float, force: bool = False) -> bool:
        if not force and t - self._last < self.period - 1e-9:
            return False
        self._last = t
        self.depth_r.update_scene(self.d, camera=self.camera)
        self.seg_r.update_scene(self.d, camera=self.camera)
        depth = self.depth_r.render().astype(np.float32)
        seg = self.seg_r.render()
        geom = np.where(seg[..., 1] == mujoco.mjtObj.mjOBJ_GEOM, seg[..., 0], -1).astype(np.int32)
        self.frames.append({"t": t, "depth": depth, "geom": geom,
                            "pos": self.d.cam_xpos[self.cam_id].copy(),
                            "mat": self.d.cam_xmat[self.cam_id].reshape(3, 3).copy(),
                            "target": self.d.mocap_pos[0].copy()})
        return True

    def close(self):
        self.depth_r.close()
        self.seg_r.close()


# ---------------------------------------------------------------------------------------- geometry
def backproject(depth, fovy_deg, cam_pos, cam_mat):
    """World coordinates (H, W, 3) of every pixel of a MuJoCo depth image.
    MuJoCo cameras look along their -z axis, with x to the right and y up."""
    h, w = depth.shape
    f = 0.5 * h / np.tan(np.radians(fovy_deg) / 2)
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    pc = np.stack([(u - w / 2) / f * depth, -(v - h / 2) / f * depth, -depth], axis=-1)
    return cam_pos + pc @ cam_mat.T


class WorkspaceMap:
    def __init__(self, grid=None, origin=(-1.0, -1.0, 0.0), voxel: float = 0.02, size=(2.0, 2.0, 0.8)):
        self.origin = np.asarray(origin, float)
        self.voxel = float(voxel)
        self.shape = tuple(int(round(s / voxel)) for s in size)
        self.grid = np.full(self.shape, UNKNOWN, np.int8) if grid is None else grid
        self.info = {}
        self._dilated = {}

    # --------------------------------------------------------------- indexing
    def index(self, pts):
        return np.floor((np.asarray(pts) - self.origin) / self.voxel).astype(int)

    def inside(self, idx):
        return np.all((idx >= 0) & (idx < np.array(self.shape)), axis=-1)

    def state_at(self, pts) -> np.ndarray:
        """UNKNOWN / FREE / OCCUPIED / DESK for each point (outside the grid = UNKNOWN)."""
        idx = self.index(np.atleast_2d(pts))
        ok = self.inside(idx)
        out = np.full(len(idx), UNKNOWN, np.int8)
        out[ok] = self.grid[idx[ok, 0], idx[ok, 1], idx[ok, 2]]
        return out

    def counts(self) -> dict:
        return {name: int((self.grid == val).sum()) for name, val in
                (("unknown", UNKNOWN), ("free", FREE), ("occupied", OCCUPIED), ("desk", DESK))}

    # --------------------------------------------------------------- building
    @classmethod
    def from_frames(cls, m, frames, fovy, max_range: float = 1.5, ray_stride: int = 3, **grid_kw):
        """Build the map from ScanRecorder frames of model m."""
        wm = cls(**grid_kw)
        robot = {m.body(b).id for b in ROBOT_BODIES}
        target_body = m.body("target").id
        geom_body = m.geom_bodyid
        desk_geoms = {m.geom("desk").id}
        occ_pts, desk_pts, free_idx = [], [], []
        for fr in frames:
            depth, geom = fr["depth"], fr["geom"]
            pts = backproject(depth, fovy, fr["pos"], fr["mat"])
            body = np.where(geom >= 0, geom_body[np.clip(geom, 0, None)], -1)
            is_robot = np.isin(body, list(robot))
            is_target = body == target_body
            hit = (geom >= 0) & (depth < max_range) & ~is_robot & ~is_target
            is_desk = hit & np.isin(geom, list(desk_geoms))
            occ_pts.append(pts[hit & ~is_desk])
            desk_pts.append(pts[is_desk])
            # free space: march along (a subsample of) rays up to just before what they hit
            sub = np.zeros_like(hit)
            sub[::ray_stride, ::ray_stride] = True
            carve = sub & ~is_robot & ~is_target
            end = np.where(hit, depth, max_range)[carve]          # empty pixels: free up to max range
            dirs = pts[carve] - fr["pos"]
            dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-9)
            dist_along = np.where(hit[carve], np.linalg.norm(pts[carve] - fr["pos"], axis=1), max_range)
            steps = np.arange(0.0, max_range, wm.voxel * 0.5)
            for s0 in range(0, len(steps), 64):                     # chunked to keep memory small
                st = steps[s0:s0 + 64]
                keep = st[None, :] < (dist_along[:, None] - wm.voxel)
                p = fr["pos"] + dirs[:, None, :] * st[None, :, None]
                free_idx.append(wm.index(p[keep]))
        free = np.concatenate(free_idx) if free_idx else np.zeros((0, 3), int)
        free = free[wm.inside(free)]
        wm.grid[free[:, 0], free[:, 1], free[:, 2]] = FREE
        for pts, val in ((np.concatenate(desk_pts), DESK), (np.concatenate(occ_pts), OCCUPIED)):
            idx = wm.index(pts)
            idx = idx[wm.inside(idx)]
            wm.grid[idx[:, 0], idx[:, 1], idx[:, 2]] = val
        wm.points = np.concatenate(occ_pts)
        wm.desk_points = np.concatenate(desk_pts)
        wm.info = {"frames": len(frames), "max_range": max_range, "created": time.strftime("%Y-%m-%d %H:%M:%S")}
        return wm

    # --------------------------------------------------------------- collision queries
    def _obstacles(self, margin: float, unknown_is_obstacle: bool):
        key = (round(margin, 4), unknown_is_obstacle)
        if key not in self._dilated:
            occ = self.grid == OCCUPIED
            if unknown_is_obstacle:
                occ |= self.grid == UNKNOWN
            r = int(np.ceil(margin / self.voxel))
            if r > 0:
                occ = cv2.dilate(occ.reshape(self.shape[0], -1).astype(np.uint8), np.ones((2 * r + 1, 1), np.uint8))
                occ = occ.reshape(self.shape).astype(bool)                    # along x
                for axis in (1, 2):                                            # then y, then z
                    occ = np.moveaxis(occ, axis, 0)
                    shp = occ.shape
                    occ = cv2.dilate(occ.reshape(shp[0], -1).astype(np.uint8), np.ones((2 * r + 1, 1), np.uint8))
                    occ = np.moveaxis(occ.reshape(shp).astype(bool), 0, axis)
            self._dilated[key] = occ
        return self._dilated[key]

    def pose_is_safe(self, robot: "RobotSampler", q, margin: float = 0.02, unknown_is_obstacle: bool = False):
        """Is the lamp at joint angles q clear of every mapped obstacle by at least `margin`?
        Returns (safe, details). The desk is checked separately: no body point below 5 mm."""
        pts = robot.points(q)
        occ = self._obstacles(margin, unknown_is_obstacle)
        idx = self.index(pts)
        ok = self.inside(idx)
        hits = np.zeros(len(pts), bool)
        hits[ok] = occ[idx[ok, 0], idx[ok, 1], idx[ok, 2]]
        below_desk = pts[:, 2] < 0.005
        safe = not hits.any() and not below_desk.any()
        return safe, {"points": len(pts), "obstacle_hits": int(hits.sum()), "below_desk": int(below_desk.sum()),
                      "closest_hit": pts[hits][0].round(3).tolist() if hits.any() else None}

    # --------------------------------------------------------------- saving
    def save(self, path) -> None:
        np.savez_compressed(path, grid=self.grid, origin=self.origin, voxel=self.voxel,
                            info=np.array(repr(self.info)))

    @classmethod
    def load(cls, path) -> "WorkspaceMap":
        z = np.load(path)
        wm = cls(grid=z["grid"], origin=z["origin"], voxel=float(z["voxel"]),
                 size=tuple(np.array(z["grid"].shape) * float(z["voxel"])))
        return wm

    def topdown_image(self, px: int = 640, reach: float = 0.55) -> np.ndarray:
        """Map seen from above (BGR image). Obstacles coloured by height, free space light, desk
        surface beige, unknown dark; lamp base square and its reach circle drawn on top."""
        g = self.grid
        occ = g == OCCUPIED
        has_occ = occ.any(axis=2)
        top = np.where(occ, np.arange(self.shape[2])[None, None, :], -1).max(axis=2)
        img = np.full(self.shape[:2] + (3,), (40, 40, 40), np.uint8)                  # unknown
        img[(g == DESK).any(axis=2)] = (150, 190, 215)                                    # desk (beige)
        img[(g == FREE).any(axis=2) & ~(g == DESK).any(axis=2)] = (225, 225, 225)
        if has_occ.any():
            h = (255 * np.clip(top / max(1, self.shape[2] - 1) * 1.6, 0, 1)).astype(np.uint8)
            col = cv2.applyColorMap(h.reshape(-1, 1), cv2.COLORMAP_TURBO).reshape(self.shape[:2] + (3,))
            img[has_occ] = col[has_occ]
        img = np.flipud(np.transpose(img, (1, 0, 2)))     # x to the right, y up
        img = np.ascontiguousarray(np.rot90(img, 0))
        img = cv2.resize(img, (px, px), interpolation=cv2.INTER_NEAREST)
        s = px / (self.shape[0] * self.voxel)
        to_px = lambda x, y: (int((x - self.origin[0]) * s), int(px - (y - self.origin[1]) * s))
        cv2.rectangle(img, to_px(-0.06, 0.06), to_px(0.06, -0.06), (255, 255, 255), 2)
        cv2.circle(img, to_px(0, 0), int(reach * s), (255, 255, 255), 1, cv2.LINE_AA)
        cv2.arrowedLine(img, to_px(0, 0), to_px(0.15, 0), (255, 255, 255), 2, tipLength=0.3)
        cv2.putText(img, "lamp", to_px(-0.06, -0.08), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(img, "reach", to_px(reach * 0.72, reach * 0.72), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        legend = [((40, 40, 40), "unknown"), ((225, 225, 225), "free"), ((150, 190, 215), "desk"),
                  ((60, 60, 220), "obstacle (colour = height)")]
        for i, (c, name) in enumerate(legend):
            y = 18 + 20 * i
            cv2.rectangle(img, (10, y - 10), (24, y + 4), c, -1)
            cv2.rectangle(img, (10, y - 10), (24, y + 4), (255, 255, 255), 1)
            cv2.putText(img, name, (30, y + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        return img


# ---------------------------------------------------------------------------------------- robot body
class RobotSampler:
    """Points spread over the lamp's moving parts (arms, neck, head) at any joint pose, for collision checks."""

    def __init__(self, m):
        self.m = m
        self.d = mujoco.MjData(m)
        from jerry.sim.lamp import JOINTS
        self.qadr = [m.joint(j).qposadr[0] for j in JOINTS]
        bodies = {m.body(b).id for b in MOVING_BODIES}
        self.local = []                     # (geom id, local points)
        for g in range(m.ngeom):
            if m.geom_bodyid[g] not in bodies or (m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0):
                continue
            t, size = m.geom_type[g], m.geom_size[g]
            if t == mujoco.mjtGeom.mjGEOM_BOX or t == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
                a = [np.linspace(-s, s, 3) for s in size]
                p = np.stack(np.meshgrid(*a), -1).reshape(-1, 3)
            elif t in (mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_CYLINDER):
                r, hl = size[0], size[1]
                zs = np.linspace(-hl - (r if t == mujoco.mjtGeom.mjGEOM_CAPSULE else 0),
                                 hl + (r if t == mujoco.mjtGeom.mjGEOM_CAPSULE else 0), 5)
                ang = np.linspace(0, 2 * np.pi, 6, endpoint=False)
                p = np.array([[r * np.cos(a), r * np.sin(a), z] for z in zs for a in ang])
            elif t == mujoco.mjtGeom.mjGEOM_MESH:
                mid = m.geom_dataid[g]
                v = m.mesh_vert[m.mesh_vertadr[mid]: m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
                p = v[:: max(1, len(v) // 80)]
            else:
                continue
            self.local.append((g, p))

    def points(self, q) -> np.ndarray:
        self.d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.d)
        out = [self.d.geom_xpos[g] + p @ self.d.geom_xmat[g].reshape(3, 3).T for g, p in self.local]
        return np.concatenate(out)


# ---------------------------------------------------------------------------------------- saving a scan
def save_ply(path, pts, desk_pts=None) -> None:
    """ASCII PLY point cloud; obstacles coloured by height, desk points beige."""
    allp = [pts] + ([desk_pts] if desk_pts is not None and len(desk_pts) else [])
    h = np.clip(pts[:, 2] / 0.6, 0, 1)
    col = cv2.applyColorMap((255 * h).astype(np.uint8).reshape(-1, 1), cv2.COLORMAP_TURBO).reshape(-1, 3)[:, ::-1]
    cols = [col] + ([np.tile([215, 190, 150], (len(desk_pts), 1))] if len(allp) > 1 else [])
    P, C = np.concatenate(allp), np.concatenate(cols).astype(int)
    with open(path, "w") as f:
        f.write(f"ply\nformat ascii 1.0\nelement vertex {len(P)}\nproperty float x\nproperty float y\n"
                "property float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        for (x, y, z), (r, g, b) in zip(P, C):
            f.write(f"{x:.4f} {y:.4f} {z:.4f} {r} {g} {b}\n")


def save_scan(recorder: ScanRecorder, out_dir) -> tuple[Path, WorkspaceMap]:
    """Build the map from a recorder's frames and write map.npz, points.ply, topdown.png, frames.npz."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    wm = WorkspaceMap.from_frames(recorder.m, recorder.frames, recorder.fovy)
    wm.save(out / "map.npz")
    pts = wm.points[:: max(1, len(wm.points) // 60000)]
    desk = wm.desk_points[:: max(1, len(wm.desk_points) // 20000)]
    save_ply(out / "points.ply", pts, desk)
    cv2.imwrite(str(out / "topdown.png"), wm.topdown_image())
    fr = recorder.frames
    np.savez_compressed(out / "frames.npz", depth=np.array([f["depth"] for f in fr], np.float16),
                        geom=np.array([f["geom"] for f in fr], np.int16), cam_pos=np.array([f["pos"] for f in fr]),
                        cam_mat=np.array([f["mat"] for f in fr]), t=np.array([f["t"] for f in fr]),
                        fovy=recorder.fovy)
    return out, wm
