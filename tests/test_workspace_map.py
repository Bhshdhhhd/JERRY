"""Scan mode and workspace mapping: accuracy of the point cloud, the map, and pose-safety checks."""
import mujoco
import numpy as np
import pytest

from jerry import MODEL_XML
from jerry.behavior.sleep import POSE_ACTIVE, ScanAnimation, SleepController, State
from jerry.perception.workspace_map import (DESK, FREE, OCCUPIED, ROBOT_BODIES, UNKNOWN, RobotSampler,
                                           ScanRecorder, WorkspaceMap)
from jerry.sim.lamp import JOINTS, MOTORS

SCENE = MODEL_XML.parent / "scene_desk.xml"


@pytest.fixture(scope="module")
def scanned():
    """Run a full 360 deg scan in the desk scene (frames at 4 Hz to keep the test quick)."""
    m = mujoco.MjModel.from_xml_path(str(SCENE))
    d = mujoco.MjData(m)
    qadr = [m.joint(j).qposadr[0] for j in JOINTS]
    act = [m.actuator(a).id for a in MOTORS]
    d.qpos[qadr] = POSE_ACTIVE; d.ctrl[act] = POSE_ACTIVE; d.mocap_pos[0] = [0.6, 0, 0.4]
    mujoco.mj_forward(m, d)
    rec = ScanRecorder(m, d, rate_hz=4.0)
    c = SleepController(); c.reset(0.0, d.mocap_pos[0]); c.press("scan")
    t, contacts, finished = 0.0, 0, False
    while t < 40.0:
        cmd = c.update(t, d.qpos[qadr].copy(), d.mocap_pos[0])
        finished |= c.scan_finished
        if not cmd.policy:
            d.ctrl[act] = cmd.q
        for _ in range(10):
            mujoco.mj_step(m, d)
            contacts = max(contacts, d.ncon)
        t += 0.02
        if c.scanning_turn(t):
            rec.capture(t)
    wm = WorkspaceMap.from_frames(m, rec.frames, rec.fovy)
    rec.close()
    return m, d, qadr, wm, contacts, finished, c


def test_scan_turns_a_full_circle_without_touching_anything(scanned):
    m, d, qadr, wm, contacts, finished, c = scanned
    assert finished and c.state == State.AWAKE and contacts == 0
    assert d.qpos[qadr][0] == pytest.approx(POSE_ACTIVE[0] + 2 * np.pi, abs=0.03)


def test_points_lie_on_real_surfaces(scanned):
    m, _, _, wm, *_ = scanned
    dd = mujoco.MjData(m); mujoco.mj_forward(m, dd)
    objs = [g for g in range(m.ngeom) if m.geom_contype[g] and m.body(m.geom_bodyid[g]).name in
            ("book", "mug", "monitor", "plant", "laptop", "world") and m.geom(g).name != "desk"]

    def sdist(p, g):
        x = dd.geom_xmat[g].reshape(3, 3).T @ (p - dd.geom_xpos[g]); s = m.geom_size[g]; t = m.geom_type[g]
        if t == mujoco.mjtGeom.mjGEOM_BOX:
            q = np.abs(x) - s; return np.linalg.norm(np.maximum(q, 0)) + min(q.max(), 0)
        if t == mujoco.mjtGeom.mjGEOM_CYLINDER:
            r, h = np.hypot(x[0], x[1]) - s[0], abs(x[2]) - s[1]
            return np.hypot(max(r, 0), max(h, 0)) + min(max(r, h), 0)
        return np.linalg.norm(x) - s[0]
    pts = wm.points[:: max(1, len(wm.points) // 1500)]
    err = np.array([min(abs(sdist(p, g)) for g in objs) for p in pts])
    assert np.percentile(err, 95) < 0.003
    assert abs(np.median(wm.desk_points[:, 2])) < 0.002


def test_map_labels_known_places(scanned):
    _, _, _, wm, *_ = scanned
    assert wm.state_at([0.36, 0.20, 0.025])[0] == OCCUPIED      # the book
    assert wm.state_at([-0.46, 0.05, 0.40])[0] == OCCUPIED      # the monitor screen
    assert wm.state_at([0.30, 0.00, 0.30])[0] == FREE           # air in front of the lamp
    assert wm.state_at([0.40, -0.05, 0.001])[0] == DESK         # desk surface
    assert wm.state_at([-0.95, 0.0, 0.3])[0] == UNKNOWN         # behind the wall


def test_pose_safety_never_misses_a_real_collision(scanned):
    m, d, qadr, wm, *_ = scanned
    rs = RobotSampler(m)
    robot = {m.body(b).id for b in ROBOT_BODIES}
    target = m.body("target").id
    rng = np.random.default_rng(1)
    lo, hi = np.radians([-180, -85, 5, 5, -90]), np.radians([180, 85, 175, 115, 90])
    dd = mujoco.MjData(m)
    missed = wrong_rejects = collisions = 0
    for _ in range(150):
        q = rng.uniform(lo, hi)
        dd.qpos[qadr] = q; mujoco.mj_forward(m, dd)
        hit = any((m.geom_bodyid[c.geom1] in robot) != (m.geom_bodyid[c.geom2] in robot)
                  and target not in (m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]) for c in dd.contact[:dd.ncon])
        safe, _ = wm.pose_is_safe(rs, q, margin=0.0)
        collisions += hit
        missed += hit and safe
        wrong_rejects += (not hit) and (not safe)
    assert collisions > 10 and missed == 0 and wrong_rejects <= 5
    assert wm.pose_is_safe(rs, POSE_ACTIVE, margin=0.02)[0]


def test_save_and_load_round_trip(scanned, tmp_path):
    *_, wm, _, _, _ = scanned[:4] + scanned[4:]
    wm = scanned[3]
    wm.save(tmp_path / "map.npz")
    back = WorkspaceMap.load(tmp_path / "map.npz")
    assert np.array_equal(back.grid, wm.grid) and back.voxel == wm.voxel
