# JERRY roadmap

This document is the project plan: the goal, how the work is split into layers, what each milestone must
deliver to count as done, where it stands, and what comes next. Status is as of **v0.5.0 (16 Dec 2026)**.

## 1. Goal

Build a desk-lamp companion robot whose movement is **learned, expressive and useful**:

- it keeps its attention on the person at the desk (gaze),
- it shows a recognisable character through *how* it moves (moods),
- it reacts to what the person does (presence, idleness, sleep and wake),
- and it still works as a lamp (keeps the work area lit).

All development happens in simulation (MuJoCo) first, so that every behaviour can be trained, measured and
compared against a non-learned baseline before any hardware exists.

## 2. Principles

1. **One layer at a time.** Each layer builds on the one below and is evaluated before the next starts.
2. **Always against a baseline.** Every learned controller is compared with the Jacobian look-at controller
   (`src/jerry/controllers/jacobian.py`) on the same seeds and targets.
3. **Honest records.** Every training run, including failed ones, is logged with its config and evaluation
   (`docs/experiments.md`, `results/layer*/runs/`).
4. **Reproducible.** A config file fully defines a run; released policies ship with their config (`models/`).
5. **Tested.** Behaviour that can be specified (poses, timings, safety, interfaces) has automated tests.

## 3. Architecture

```mermaid
flowchart LR
    U["User / target<br/>(sim ball now, webcam later)"] --> P["Perception<br/>sim/sensors.py<br/>perception/workspace_map.py"]
    P --> B["Behaviour state machine<br/>behavior/sleep.py<br/>awake · falling asleep · asleep<br/>waking · scanning"]
    B -- "awake" --> L["Learned policy (PPO)<br/>gaze + mood input<br/>models/layer2_moods"]
    B -- "transitions" --> A["Keyframe animations"]
    L --> M["5 joint motors + light"]
    A --> M
    J["Jacobian baseline<br/>controllers/jacobian.py"] -. "compared with" .-> L
    R["runtime/live.py<br/>LampRuntime"] --- B
```

The runtime (`LampRuntime`) runs at 50 Hz: it reads the user's inputs, asks the behaviour state machine what
to do, and either queries the active policy (picked by mood) or plays an animation. Physics runs at 500 Hz.

## 4. Milestones

Status: ✅ done · 🟡 partly done · ⬜ planned.

### Layer 1: gaze tracking ✅

| | |
|---|---|
| Objective | A policy keeps the head's gaze on a moving target, smoothly and with little energy. |
| Deliverables | `JerryGaze-v0` environment; reward with tracking, smoothness, energy and safety terms; curriculum; evaluation script; released policy. |
| Acceptance | ≥ 85 % of time within 5° on every target mode; re-acquire a jumped target in < 0.5 s; more accurate than the Jacobian baseline. |
| Result | Run 3 (`models/layer1_gaze`): 85–97 % within 5°, median 0.7–0.9°, re-acquire 0.31 s (baseline: 38–88 %, 2.2–7.3°, 0.66 s). |
| Known gap | Uses 3–12× more energy and is jerkier than the baseline; tracks from a leaned-back posture (shoulder at −85°). |

### Layer 2: moods 🟡

| | |
|---|---|
| Objective | One network that tracks in several recognisable styles, selected by a mood input. |
| Deliverables | `JerryMood-v0` (mood one-hot in the observation); style rewards per mood (`envs/rewards/style.py`); per-mood evaluation. |
| Acceptance | Each mood measurably different on its style metric (distance, height, speed, energy) while gaze error stays < 6°. |
| Result | Run 4 (`models/layer2_moods`): awake 3.7° (upright active posture), curious 4.3° (leans in to 0.47 m), sleepy 5.1° (head low at 0.21 m, 38 % less energy). |
| Remaining | Train **shy** and **excited** (rewards defined, not trained); check across 3+ seeds. |

### Layer 3: reacting to the user 🟡

| # | Milestone | Status | Notes |
|---|---|---|---|
| 3.1 | Sleep/wake behaviour: F8/F9, 30 s idle, wake on movement or any control, lifelike staged animations | ✅ | `behavior/sleep.py`, `runtime/live.py`, tests in `tests/test_sleep.py` |
| 3.2 | Scan mode and workspace map: 360° depth scan → voxel map, point cloud, `pose_is_safe()` | ✅ | `perception/workspace_map.py`; points within ~1 mm of real surfaces; no missed collisions in 500 random poses |
| 3.3 | Webcam perception: MediaPipe face tracking replaces the simulated target (position, presence, attention) | ⬜ | Same `target` interface as the sim ball, so policies need no change |
| 3.4 | Mood selection: rules that pick the mood from perception (e.g. curious when the user leans in, sleepy after long idleness) | ⬜ | Replaces manual mood choice; logged so behaviour is explainable |
| 3.5 | Collision-aware motion: use the workspace map as a safety filter on joint targets, then as a training penalty | ⬜ | Filter first (no retraining), then a collision term in the reward |

### Layer 4: still a lamp ⬜

| | |
|---|---|
| Objective | Keep a work area (a book on the desk) lit while still glancing at the user: usefulness against expressiveness. |
| Deliverables | `envs/lamp_task_env.py` and `envs/rewards/illumination.py` (stubs exist); desk scene with a book; light-cone ray-cast reward. |
| Acceptance | Book lit ≥ 90 % of the time while the user is glanced at regularly; trade-off curve reported. |

### Layer 5: towards hardware ⬜ (future)

Bill of materials and actuator choice, system identification of the real motors, domain randomisation in
training, exporting the policy (e.g. ONNX) to an onboard computer, and a first sim-to-real test of Layer 1.

## 5. Evaluation protocol

- **Seeds and targets.** 10 episodes per target mode with seeds 0–9; modes: smooth, still, jumps, drift.
  The same seeds are used for every controller.
- **Layer 1 metrics.** Mean and median gaze error, % of time within 5°, re-acquire time after a jump,
  jerk RMS, energy per episode, return. Script: `scripts/eval/evaluate_gaze.py` → `results/layer1/eval.md`.
- **Layer 2 metrics.** Per mood: gaze error, eye–target distance, eye height, head speed, re-acquire time,
  energy, jerk, compared with the Layer 1 policy. Script: `scripts/eval/evaluate_moods.py` → `results/layer2/eval.md`.
- **Behaviour.** Timings, poses, clearances and safety are checked by the test suite (`make test`).

## 6. Next steps (in order)

1. Multi-seed check of both released policies (`scripts/train/train_seeds.sh`) to confirm the results are not a lucky seed.
2. Train the shy and excited moods (Layer 2).
3. Safety filter from the workspace map (3.5, filter part).
4. Webcam perception with MediaPipe (3.3), then mood-selection rules (3.4).
5. Layer 4 illumination task.

## 7. Risks

| Risk | Effect | Mitigation |
|---|---|---|
| Reward hacking | Policy satisfies the reward in an unwanted way (seen: Layer 1 learned a leaned-back posture) | Posture/style terms (Layer 2 awake), visual review of every run, baseline comparison |
| Single-seed results | Reported gains may not repeat | Multi-seed training and summary (`train_seeds.sh`, `summarize_seeds.py`) |
| Sim-to-real gap | Policies may not transfer to real motors | System identification and domain randomisation before hardware (Layer 5) |
| CPU-only compute | Long training runs limit iteration speed | Small networks, 2–4 M step runs, curriculum to speed up learning |
