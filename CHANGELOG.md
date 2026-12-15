# Changelog

All notable changes, newest first. Versions follow [semantic versioning](https://semver.org/) (0.x: research code, interfaces may change).

## 0.5.0 — 2026-12-16

- Project renamed from DUMe to **JERRY** (Just Evolving, Rewiring and Recognising You): package `jerry`,
  environments `JerryGaze-v0` / `JerryMood-v0`, model `assets/mjcf/jerry.xml`. The old ids
  `DumeGaze-v0` / `DumeMood-v0` still work, so older run configs load.
- Standard layout: `scripts/` grouped into `train/`, `eval/`, `demo/`, `record/`, `tools/`; results split
  per layer; the model generator moved to `scripts/tools/gen_model.py`.
- Released policies ship in `models/` (`layer1_gaze`, `layer2_moods`) with a model card.
- Jacobian baseline is first-class: `controllers/jacobian.py` (`JacobianTracker`), `--jacobian` in the live
  viewer and the gaze recorder, and in every Layer 1 evaluation.
- Added `docs/ROADMAP.md`, `Makefile`, `LICENSE` (MIT) and this changelog; README rewritten.

## 0.4.2 — 2026-12-15

- The `mood_select` slider is removed from the model; the viewer's mood row shows what the lamp is actually
  doing (awake, sleepy while falling asleep, asleep, waking up, scanning).
- Enter pauses and resumes the trained policy (before, it only toggled the simple camera tracker).
- The Layer 2 "awake" mood is the recommended tracking posture (upright arm).

## 0.4.0 — 2026-12-14

- Falling asleep takes ~9.7 s: the head droops and nods back 3–4 times, gives up, then the upper arm and
  the lower arm come to rest.
- Falls asleep after 30 s with no activity; moving any control slider or pressing F9 wakes it, also while
  it is still falling asleep.
- Moods from two policies: `--moods-from` adds moods another run has.
- Scan mode (F10): a slow 360° turn records depth frames and builds a voxel workspace map
  (`jerry.perception.workspace_map`) with point cloud, top-down image and `pose_is_safe()`;
  desk scene `assets/mjcf/scene_desk.xml`; headless `scripts/demo/run_scan.py`.

## 0.3.0 — 2026-12-14

- Layer 2 run 4: adds the "awake" mood (tracks near the designed active pose).
- Sleep/wake behaviour (`jerry.behavior.sleep`): F8 falls asleep, F9 wakes (slow 5 s if asleep, fast if
  dozing off), idle timer, wake on movement; `LampRuntime` for live use.

## 0.2.0 — 2026-12-13

- Layer 2: one policy with a mood input and style rewards; curious and sleepy trained (runs 1–3).

## 0.1.0 — 2026-12-12

- MuJoCo model of the 5-DOF lamp with a sensor head (RGB, depth/IR, dot projector, lidar) and dimmable light.
- Layer 1 gaze tracking with PPO: runs 1–5, run 3 released (dense reward term + penalty curriculum).
- Jacobian look-at baseline, evaluation with fixed seeds, live viewer with sensor feeds, tests.
