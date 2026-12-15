"""Layer 1 environment: JerryGazeEnv.

The lamp must keep its gaze (the RGB camera axis) on a moving target, smoothly and with little
energy. Gymnasium API.

Timing      physics 500 Hz, policy 50 Hz (frame_skip = 10), episodes 10 s (500 steps)
Action (5)  in [-1, 1]: change of each joint's target angle this step, scaled by the motor's
            speed limit (MAX_SPEED * dt), so no command can exceed what the motor can do.
            A first-order filter blends each command with the previous one:
            applied = beta * previous_applied + (1 - beta) * action   (beta = action_filter).
Observation (23):
            sin, cos of J1 | J2..J5 angles | 5 joint speeds (x0.1)
            | target direction in the gaze frame (3) | target distance (1)
            | target velocity in the gaze frame (3) | previous applied (filtered) action (5)
            The gaze frame's axes are (down, left, forward), so a centred target is (0, 0, 1).
Reward      see jerry.envs.rewards.gaze
Episode end time limit only (truncated); collisions are penalised, not terminal.
"""
from __future__ import annotations

from dataclasses import asdict

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from jerry.envs.rewards.gaze import GazeRewardWeights, gaze_reward
from jerry.sim.lamp import (BRIGHTNESS, JOINTS, MAX_SPEED, MOTORS, N_JOINTS, gaze_error,
                           gaze_frame, load_model)
from jerry.sim.targets import TargetConfig, TargetMotion

LIMIT_MARGIN = np.radians(5.0)


class JerryGazeEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(self, frame_skip: int = 10, episode_seconds: float = 10.0,
                 reward: dict | None = None, target: dict | None = None,
                 init_noise_deg: dict | None = None, speed_scale: float = 1.0, penalty_scale: float = 1.0,
                 action_filter: float = 0.0, xml_path: str | None = None,
                 render_mode: str | None = None, render_size=(480, 640), camera: str = "three_quarter"):
        self.m, self.d = load_model(xml_path)   # xml_path: another scene, e.g. assets/mjcf/scene_desk.xml
        self.frame_skip = frame_skip
        self.dt = self.m.opt.timestep * frame_skip
        self.max_steps = int(round(episode_seconds / self.dt))
        self.w = GazeRewardWeights(**(reward or {}))
        self.target_cfg = TargetConfig(**(target or {}))
        self.init_noise = init_noise_deg or {"j1": 30, "j2": 30, "j3": 30, "j4": 30, "j5": 30}
        self.speed_scale = speed_scale
        self.penalty_scale = penalty_scale
        self.action_filter = float(action_filter)
        self.speed_limit = MAX_SPEED.copy()      # per-joint rad/s; Layer 2 moods can lower it
        self.render_mode, self.render_size, self.camera = render_mode, render_size, camera
        self._renderer = None

        m = self.m
        self.qadr = np.array([m.joint(j).qposadr[0] for j in JOINTS])
        self.vadr = np.array([m.joint(j).dofadr[0] for j in JOINTS])
        self.act = np.array([m.actuator(a).id for a in MOTORS])
        self.bright = m.actuator(BRIGHTNESS).id
        self.lo = np.array([m.jnt_range[m.joint(j).id][0] if m.jnt_limited[m.joint(j).id] else -np.inf for j in JOINTS])
        self.hi = np.array([m.jnt_range[m.joint(j).id][1] if m.jnt_limited[m.joint(j).id] else np.inf for j in JOINTS])
        self.target_geom = m.geom("target_head").id
        self.home = m.key("sketch").qpos[self.qadr].copy()

        self.action_space = spaces.Box(-1.0, 1.0, (N_JOINTS,), np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (23,), np.float32)
        self.targets = TargetMotion(self.target_cfg, np.random.default_rng())

    # ------------------------------------------------------------------ helpers
    def set_speed_scale(self, s: float) -> None:
        """Curriculum hook: scale target speeds (applies from the next reset)."""
        self.speed_scale = float(s)

    def set_penalty_scale(self, s: float) -> None:
        """Curriculum hook: scale the smoothness/energy/base/limit penalties (0-1)."""
        self.penalty_scale = float(s)

    def _target_pos(self):
        return self.d.mocap_pos[0].copy()

    def observe(self) -> np.ndarray:
        """Observation from the current MuJoCo state (also used live in the viewer)."""
        q = self.d.qpos[self.qadr]
        dq = self.d.qvel[self.vadr]
        p, R = gaze_frame(self.d)
        v = self._target_pos() - p
        dist = np.linalg.norm(v)
        direction = R.T @ v / (dist + 1e-9)
        tvel = R.T @ self._target_vel
        return np.concatenate([[np.sin(q[0]), np.cos(q[0])], q[1:], 0.1 * dq,
                               direction, [dist], tvel, self.prev_action]).astype(np.float32)

    def apply_action(self, action: np.ndarray) -> np.ndarray:
        """Filter a normalised action, turn it into new joint targets (rate-limited by motor speed)
        and return the applied action. The caller stores it as prev_action."""
        a = np.clip(np.asarray(action, float), -1, 1)
        b = self.action_filter
        applied = b * self.prev_action + (1.0 - b) * a
        tgt = self.d.ctrl[self.act] + applied * self.speed_limit * self.dt
        self.d.ctrl[self.act] = np.clip(tgt, self.lo, self.hi)
        return applied

    # ------------------------------------------------------------------ Gym API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.targets.rng = self.np_random
        self.targets.speed_scale = self.speed_scale
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        noise = np.radians([self.init_noise[k] for k in ("j1", "j2", "j3", "j4", "j5")])
        q = self.home + self.np_random.uniform(-noise, noise)
        q = np.clip(q, self.lo + LIMIT_MARGIN, self.hi - LIMIT_MARGIN)
        d.qpos[self.qadr] = q
        d.ctrl[self.act] = q
        d.ctrl[self.bright] = 1.0
        mode = (options or {}).get("target_mode")
        d.mocap_pos[0] = self.targets.reset(mode)
        self._target_vel = np.zeros(3)
        self.t = 0.0
        self.steps = 0
        self.prev_action = np.zeros(N_JOINTS)
        mujoco.mj_forward(m, d)
        return self.observe(), self._info({})

    def step(self, action):
        m, d = self.m, self.d
        applied = self.apply_action(action)
        qvel_before = d.qvel[self.vadr].copy()
        energy = 0.0
        for _ in range(self.frame_skip):
            mujoco.mj_step(m, d)
            energy += np.abs(d.actuator_force[self.act] * d.qvel[self.vadr]).sum() * m.opt.timestep
        self.t += self.dt
        self.steps += 1
        old = d.mocap_pos[0].copy()
        d.mocap_pos[0] = self.targets.position(self.t)
        self._target_vel = (d.mocap_pos[0] - old) / self.dt
        mujoco.mj_forward(m, d)

        accel_sq = float(np.sum(((d.qvel[self.vadr] - qvel_before) / self.dt) ** 2))
        theta = gaze_error(d, self._target_pos())
        q = d.qpos[self.qadr]
        n_near = int(np.sum((q - self.lo < LIMIT_MARGIN) | (self.hi - q < LIMIT_MARGIN)))
        reward, terms = gaze_reward(theta, applied, self.prev_action, energy / self.dt,
                                    d.qvel[self.vadr][0], d.ncon > 0, n_near, self.w,
                                    self.penalty_scale, accel_sq,
                                    float(np.abs(d.qvel[self.vadr][1:3]).sum()))
        self.prev_action = applied
        truncated = self.steps >= self.max_steps
        info = self._info(terms, theta=theta, energy=energy)
        return self.observe(), float(reward), False, truncated, info

    def _info(self, terms, theta=None, energy=0.0):
        if theta is None:
            theta = gaze_error(self.d, self._target_pos())
        return {"gaze_err_deg": float(np.degrees(theta)), "energy_j": float(energy),
                "contacts": int(self.d.ncon), "target_mode": self.targets.mode,
                "jumped": bool(self.targets.jumped_at and abs(self.targets.jumped_at[-1] - self.t) < 1e-6 + self.dt / 2),
                **{f"r_{k}": v for k, v in terms.items()}}

    def render(self):
        if self.render_mode != "rgb_array":
            return None
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.m, *self.render_size)
        self._renderer.update_scene(self.d, camera=self.camera)
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def config(self) -> dict:
        return {"reward": asdict(self.w), "target": asdict(self.target_cfg)}
