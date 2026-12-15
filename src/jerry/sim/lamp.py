"""Load the JERRY model and expose its joints, actuators and lamp brightness."""
from __future__ import annotations

import mujoco
import numpy as np

from jerry import MODEL_XML

JOINTS = ("j1_base_yaw", "j2_shoulder", "j3_elbow", "j4_head_pitch", "j5_head_pan")
MOTORS = ("a1_base_yaw", "a2_shoulder", "a3_elbow", "a4_head_pitch", "a5_head_pan")
BRIGHTNESS = "lamp_brightness"
# Motor speed limits (rad/s), used to rate-limit commanded joint targets.
MAX_SPEED = np.array([6.0, 6.0, 6.0, 10.0, 10.0])
N_JOINTS = len(JOINTS)


def load_model(xml_path=None) -> tuple[mujoco.MjModel, mujoco.MjData]:
    m = mujoco.MjModel.from_xml_path(str(xml_path or MODEL_XML))
    return m, mujoco.MjData(m)


class Brightness:
    """Applies the lamp_brightness control (0 = off, 1 = full) to the face glow and lamp light."""

    def __init__(self, m: mujoco.MjModel):
        self.m = m
        self.face = m.material("face").id
        self.light = m.light("lamp_light").id
        self.face_on = m.mat_rgba[self.face, :3].copy()
        self.face_off = np.array([0.55, 0.56, 0.55])
        self.base_diffuse = m.light_diffuse[self.light].copy()
        self.base_specular = m.light_specular[self.light].copy()

    def apply(self, b: float) -> None:
        b = float(np.clip(b, 0.0, 1.0))
        m = self.m
        m.mat_emission[self.face] = 0.05 + 0.95 * b
        m.mat_rgba[self.face, :3] = self.face_off + (self.face_on - self.face_off) * b
        m.light_diffuse[self.light] = self.base_diffuse * b
        m.light_specular[self.light] = self.base_specular * b
        m.light_active[self.light] = b > 0.01


def gaze_frame(d: mujoco.MjData) -> tuple[np.ndarray, np.ndarray]:
    """Position and rotation (columns: down, left, forward) of the gaze site at the RGB camera."""
    s = d.site("gaze")
    return s.xpos.copy(), s.xmat.reshape(3, 3).copy()


def gaze_error(d: mujoco.MjData, target: np.ndarray) -> float:
    """Angle (rad) between the gaze direction and the direction to the target."""
    p, R = gaze_frame(d)
    v = target - p
    return float(np.arccos(np.clip(R[:, 2] @ v / (np.linalg.norm(v) + 1e-9), -1.0, 1.0)))
