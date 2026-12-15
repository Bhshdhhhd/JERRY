# JERRY manual and guide

v0.5.0 · 16 Dec 2026 · Abhay Mallik

## 1. Overview

JERRY (Just Evolving, Rewiring and Recognising You) is a 5-DOF desk lamp companion robot whose motor control is learned with reinforcement learning (PPO) in the MuJoCo simulator. This manual explains how to set up the repo, what every part does, how to train and evaluate policies, and where future work goes.

The project is built in four layers, each added on top of the one before:

| Layer | Goal | Status |
| --- | --- | --- |
| 1. Gaze tracking | One policy keeps the head's gaze on a moving target, smoothly and with little energy | Done: run 3 is the policy |
| 2. Moods | A mood input (awake, curious, shy, excited, sleepy) plus a style reward per mood: one network, many styles | Done: awake, curious, sleepy (run 4) |
| 3. Reacting to the user | Webcam (MediaPipe) and rules that switch the mood: an attention-and-affect layer over the learned controller | Started: sleep/wake behaviour (F8/F9, 30 s idle, wake on movement or any control); 360° scan and workspace map (F10) |
| 4. Still a lamp | Keep a book on the desk lit while glancing at the user: usefulness against expressiveness | Planned |

The full plan, with acceptance criteria per milestone, is in [ROADMAP.md](ROADMAP.md). A Jacobian look-at controller (`src/jerry/controllers/jacobian.py`) is kept as the baseline every learned policy is compared with.

Tools: Python 3.11, MuJoCo 4.1, Gymnasium, Stable-Baselines3 (PPO), PyTorch, OpenCV, TensorBoard, pytest, git.

## 2. Quick start

Setup takes about five minutes on the MacBook Pro (M3 Pro) and uses the existing `rl` virtual environment. These commands assume the venvs live in `~/Projects/robotics/venvs/`; adjust the path if `rl` is elsewhere.

**1. Unpack the repo** into a new folder (your older project folders stay untouched):

```bash
cd ~/Projects/robotics
tar -xzf ~/Downloads/JERRY_v0.5.0.tar.gz     # creates ~/Projects/robotics/JERRY
cd JERRY
```

**2. Install** the package and its dependencies into the `rl` venv:

```bash
source ~/Projects/robotics/venvs/rl/bin/activate
pip uninstall -y dume          # the package's old name, if it was installed
pip install -e ".[dev]"
```

`-e` (editable) means code changes take effect without reinstalling. This also installs MuJoCo, OpenCV and `mjpython`.

**3. Check** that everything works (expect `55 passed`):

```bash
make test
```

**4. See the trained policy** in the interactive viewer; drag the peach sphere and the lamp follows it:

```bash
make demo        # = mjpython scripts/demo/view_live.py --scene desk --policy models/layer2_moods
```

**Every session afterwards:** `cd ~/Projects/robotics/JERRY` and `source ~/Projects/robotics/venvs/rl/bin/activate`. `make help` lists all shortcuts.

## 3. Repository map

The repo follows the standard Python layout: importable code in `src/jerry/`, entry-point scripts in `scripts/` (grouped by purpose), settings in `configs/`, released policies in `models/`, tests in `tests/`, and generated output kept apart from code.

```
JERRY/
├── assets/mjcf/            robot model (jerry.xml) and the desk scene (scene_desk.xml)
├── configs/                one YAML per training setup (layer1_gaze, layer2_moods)
├── docs/                   ROADMAP, design, experiments log, full manual, media
├── models/                 released policies: layer1_gaze/, layer2_moods/ (+ model card)
├── results/
│   ├── layer1/             eval.md/.csv and every run's config + evaluation (runs/)
│   ├── layer2/             same for Layer 2
│   └── videos/             demo videos
├── scripts/
│   ├── train/              train.py, train_seeds.sh
│   ├── eval/               evaluate_gaze.py, evaluate_moods.py, summarize_seeds.py
│   ├── demo/               view_live.py, run_scan.py, sensor_dashboard.py
│   ├── record/             record_gaze.py, record_moods.py, record_sleep_demo.py
│   └── tools/              gen_model.py (generates assets/mjcf/jerry.xml)
├── src/jerry/
│   ├── sim/                model loading, sensors, target motion
│   ├── envs/               Gymnasium environments and reward functions
│   ├── controllers/        Jacobian baseline
│   ├── behavior/           sleep / wake / scan state machine and animations
│   ├── perception/         scan recording and workspace map
│   ├── runtime/            LampRuntime: behaviour + policies, live
│   └── utils/              configs, policy loading, metrics
├── tests/                  pytest suite
├── Makefile                common commands (make help)
├── pyproject.toml          package metadata and dependencies
├── CHANGELOG.md
└── LICENSE
```

**Inside a run folder** (`runs/<name>_<date>_s<seed>/`):

| Item | What it is |
| --- | --- |
| `config.yaml` | Exact config used: the run can be reproduced from it |
| `best/best_model.zip`, `best/vecnormalize.pkl` | Best policy by evaluation return, and its observation normaliser |
| `model.zip`, `vecnormalize.pkl` | Policy and normaliser at the end of training |
| `checkpoints/` | Snapshots every 250k steps |
| `eval/evaluations.npz` | Evaluation returns during training |
| `tb/` | TensorBoard logs |

A policy always needs its matching `vecnormalize.pkl`; without it, the observations it sees are scaled wrongly and it fails.

## 4. The robot model

`assets/mjcf/jerry.xml` holds the whole robot and scene in one file, with no external meshes or textures. It is generated by `gen_model.py`, which computes the bell-shaped shade and the joint motors.

### Joints

| Joint | Motion | Model range | Motor class | Speed limit |
| --- | --- | --- | --- | --- |
| J1 `j1_base_yaw` | Turntable, rotates the whole lamp | Continuous | medium | 6 rad/s |
| J2 `j2_shoulder` | Lower arm forward/back (+ = forward) | −85° to +85° | large | 6 rad/s |
| J3 `j3_elbow` | Folds the upper arm over the lower arm | 5° to 175° | medium | 6 rad/s |
| J4 `j4_head_pitch` | Bends the neck back from the upper arm's line | 5° to 115° | small | 10 rad/s |
| J5 `j5_head_pan` | Turns the head left/right about the neck rod (+ = lamp's left) | −90° to +90° | small | 10 rad/s |

Motors are position-controlled with torque limits (large 1.9 N·m, medium 0.9 N·m, small 0.21 N·m). Their masses and limits still use hobby-servo estimates until real motors are chosen. A sixth actuator, `lamp_brightness`, applies no force: it is a 0–1 slider for the light, and is not part of the policy's action.

### Geometry

- **Base:** 120 × 120 × 25 mm plinth (1.2 kg with ballast, fixed to the desk) with a Ø100 mm turntable; shoulder axis 65 mm above the desk.
- **Arms:** flat 25 × 5 mm bars with rounded ends. Lower arm 160 mm (one bar); upper arm 180 mm (two bars, 50 mm apart, so the lower arm folds between them).
- **Neck:** 50 mm from the head-pitch axis to the head.
- **Head:** bell-shaped shade (110 mm, dome back with vents, flat Ø100 mm white face) mounted at a right angle to the neck.

### Sensors and cameras

A 30 mm black window in the centre of the face holds four sensors:

| Sensor | Position (seen from the front) | In simulation |
| --- | --- | --- |
| RGB camera | Centre, on the gaze axis | `rgb_cam` camera; the `gaze` site sits here |
| IR camera | Left | `ir_cam` camera, rendered as a depth image |
| Dot projector | Right | Visual part + site (MuJoCo cannot render infrared) |
| Flood illuminator | Above | Visual part + site |

Other cameras: `side` and `three_quarter` for videos. Named sensors in the XML give joint angles and speeds, motor torques, eye position, gaze direction and the target's position. The simulated lidar (121 rays, ±60°, 2 m) is computed in `sensors.py` with MuJoCo ray casts.

### Saved poses

| Pose | Description |
| --- | --- |
| `sketch` | The original sketch; eye 362 mm high, looking level |
| `glance` | Sketch pose with the head turned 30° left |
| `home` | Lower arm upright, upper arm level, looking ahead |
| `sleep` | Folded, about 13 cm tall, head looking at the desk |

### The light

Brightness (0 = off, 1 = full) sets both the face's glow and the light the lamp throws. Scripts apply it through `jerry.sim.lamp.Brightness`; in the viewer, use the `lamp_brightness` slider.

### Changing the model

1. Edit `scripts/tools/gen_model.py` (dimensions, masses, ranges, shade profile).
2. Regenerate: `python scripts/tools/gen_model.py assets/mjcf/jerry.xml`
3. Run `pytest`. The model tests check that every saved pose still holds without collisions.
4. Retrain: an old policy is not valid for a changed robot.

## 5. Layer 1 environment reference

`JerryGazeEnv` (Gymnasium id `JerryGaze-v0`, file `src/jerry/envs/gaze_env.py`) asks the lamp to keep its gaze, the RGB camera's axis, on a moving target.

### Timing

Physics runs at 500 Hz and the policy at 50 Hz (10 physics steps per action, `dt` = 0.02 s). An episode lasts 10 s (500 steps) and ends only by time limit (`truncated`); collisions are penalised, not terminal.

### Action (5 numbers in \[−1, 1\])

Each number is the change in one joint's target angle this step, as a fraction of that motor's speed limit: `new_target = old_target + a × speed_limit × dt`, clipped to the joint range. The policy therefore can never command motion faster than the motor allows. Order: J1, J2, J3, J4, J5.

### Observation (23 numbers)

| Index | Content |
| --- | --- |
| 0–1 | sin and cos of J1 (avoids the jump at 360°) |
| 2–5 | J2, J3, J4, J5 angles (rad) |
| 6–10 | Joint speeds × 0.1 |
| 11–13 | Unit direction to the target in the gaze frame (down, left, forward); a centred target is (0, 0, 1) |
| 14 | Distance to the target (m) |
| 15–17 | Target velocity in the gaze frame (m/s) |
| 18–22 | Previous action |

During training, `VecNormalize` rescales observations to zero mean and unit variance.

### Reward (per step)

```
r = 1.0 · exp(−(θ / 0.25)²)      sharp tracking: rewards precision (θ = gaze error, rad)
  + 0.5 · (1 − θ / π)            dense tracking: rewards any improvement, even from far away
  − k · 0.50 · ‖aₜ − aₜ₋₁‖²      jerky actions
  − k · 0.05 · Σ|τ · q̇|           mechanical power (W)
  − k · 0.05 · |q̇₁|               base speed: head should lead, body follow
  − 1.0 · [any contact]
  − k · 0.05 · (joints within 5° of a limit)
```

`k` is the penalty scale, ramped by the curriculum. The maximum per-step reward is 1.5, so the best possible episode return is 750. Each term is logged separately to TensorBoard as `jerry/r_<term>`.

### Target motion

Each episode the target (the user's head, a mocap sphere of radius 8 cm) follows one of four modes:

| Mode | Share | Motion |
| --- | --- | --- |
| smooth | 50 % | Random sum of sine waves |
| jumps | 25 % | Holds, then jumps to a new spot every 1.5–3 s |
| drift | 15 % | Slow sweep that bounces between the side limits |
| still | 10 % | Holds one position |

Positions span 0.4–0.9 m from the base, ±100° around it and 0.25–0.55 m high.

### Curriculum

Over the first half of training, target speed ramps from 0.3× to 1×, and the penalty scale `k` ramps from 0.1 to 1.0. The policy first learns to find and follow the target, then to do it smoothly. Run 2 showed that applying full penalties from the start prevents learning altogether.

### Start state

Each episode starts near the `sketch` pose, with each joint randomised by up to ±30°.

## 6. Command guide

Run every command from the repo root with the `rl` venv active. Use `python` for everything except the two viewer scripts, which need `mjpython` on macOS.

| Task | Command | Takes |
| --- | --- | --- |
| Run tests | `make test` (or `pytest`) | under a minute |
| Train | `python scripts/train/train.py --config configs/layer1_gaze.yaml` | \~10–15 min (3M steps, M3 Pro) |
| Watch training | `tensorboard --logdir runs`, then open http://localhost:6006 | — |
| Evaluate (Jacobian baseline vs policy) | `python scripts/eval/evaluate_gaze.py --run models/layer1_gaze` (or `runs/<run>`) | a few min |
| Record video | `python scripts/record/record_gaze.py --run models/layer1_gaze` (or `--jacobian`) | a few min |
| Live viewer + policy | `mjpython scripts/demo/view_live.py --scene desk --policy models/layer2_moods` | — |
| Live viewer, Jacobian baseline | `mjpython scripts/demo/view_live.py --jacobian --moving` | — |
| Live viewer, manual | `mjpython scripts/demo/view_live.py` | — |
| Sensor dashboard | `python scripts/demo/sensor_dashboard.py` | — |

### train.py

Trains PPO with the settings in a config file and writes a new folder in `runs/`.

| Option | Effect |
| --- | --- |
| `--config` | Config file (default `configs/layer1_gaze.yaml`) |
| `--timesteps N` | Override the number of training steps, e.g. `100000` for a quick trial |
| `--n-envs N` | Override the number of parallel environments (10 suits the M3 Pro) |
| `--seed N` | Override the random seed |
| `--name NAME` | Override the run name used in the folder |

A quick trial: `python scripts/train/train.py --timesteps 100000 --name trial`.

### train\_seeds.sh (several seeds)

Trains a config with several seeds, evaluates each run and writes `results/seeds/summary.md` with mean ± std across seeds. Use this before quoting any result: one seed can be lucky.

```bash
bash scripts/train/train_seeds.sh                                 # configs/layer1_gaze.yaml, seeds 0 1 2
bash scripts/train/train_seeds.sh configs/layer1_gaze.yaml 0 1 2 3 4
```

Each seed takes about 10–15 minutes on the M3 Pro. To summarise runs you evaluated yourself: `python scripts/eval/summarize_seeds.py results/seeds/*_eval.csv`.

### Layer 2 commands

| Task | Command |
| --- | --- |
| Train the mood policy | `python scripts/train/train.py --config configs/layer2_moods.yaml` (\~25–45 min on the M3 Pro) |
| Evaluate per mood, vs the Layer 1 policy | `python scripts/eval/evaluate_moods.py --run models/layer2_moods --reference models/layer1_gaze` → `results/layer2/eval.md` |
| Video of every mood on the same target | `python scripts/record/record_moods.py --run models/layer2_moods` → `results/videos/layer2_moods.mp4` |
| Video of every sleep/wake transition | `python scripts/record/record_sleep_demo.py --run models/layer2_moods` → `results/videos/sleep_wake_demo.mp4` |
| Live: sleep, wake and scan | `mjpython scripts/demo/view_live.py --scene desk --policy models/layer2_moods`; F8 sleep, F9 wake, F10 scan, Enter pause; the mood row shows what the lamp is doing |
| Live: Layer 1 awake + Layer 2 moods | `mjpython scripts/demo/view_live.py --policy models/layer1_gaze --moods-from models/layer2_moods` |
| Scan + workspace map (headless) | `python scripts/demo/run_scan.py [--video results/videos/scan_demo.mp4] [--check-pose J1 J2 J3 J4 J5]` |

The current Layer 2 policy is `models/layer2_moods`.

### Watching training in TensorBoard

| Plot | Healthy sign |
| --- | --- |
| `eval/mean_reward` | Rises towards 750 (run 3 reached 663 at 2M steps) |
| `jerry/gaze_err_deg` | Falls from \~100° to a few degrees |
| `jerry/r_track`, `jerry/r_coarse` | Rise |
| `jerry/r_smooth`, `jerry/r_energy` | Shrink towards 0 once the penalties are at full strength |
| `curriculum/penalty_scale`, `curriculum/target_speed` | Ramp to 1.0 by halfway |
| `train/std` | Falls slowly (exploration narrowing) |

### eval/evaluate\_gaze.py

Runs the Jacobian baseline, and the policy if `--run` is given, on all four target modes with fixed seeds. Writes `results/layer1/eval.md` and `.csv`.

| Option | Effect |
| --- | --- |
| `--run` | Policy folder (`models/...` or `runs/...`); leave out to evaluate the Jacobian baseline alone |
| `--which best\|final` | Best checkpoint (default) or the final model |
| `--episodes N` | Episodes per target mode (default 20) |
| `--out PATH` | Output path without extension (default `results/layer1/eval`) |

### record/record\_gaze.py

Records a 1280 × 720 video of the scene with the head camera as an inset and the live gaze error. By default it records one 10 s episode of each target mode, saved to `results/videos/`. Options: `--run` or `--jacobian`, `--mode smooth|still|jumps|drift`, `--seed`, `--out`.

### demo/view\_live.py (needs `mjpython`)

The interactive MuJoCo viewer, with the RGB, depth, IR and lidar feeds along the bottom and telemetry in the top-right.

- `--policy models/layer2_moods` (or any `runs/<run>`): a trained policy drives the lamp.
- `--jacobian`: the Jacobian baseline drives the lamp, to compare with the policies.
- `--moods-from DIR`: add the moods of another policy (e.g. Layer 1 for awake + Layer 2 for curious and sleepy).
- `--scene desk`: the desk scene with objects to scan (F10).
- `--track`: a simple pixel-based controller follows the target (no policy).
- `--moving`: the target moves by itself.

In the viewer:

- **Move the target:** double-click the peach sphere, then Ctrl + right-drag.
- **Move joints by hand:** Control panel sliders `a1`–`a5` (without a policy, or after pausing it with Enter).
- **Brightness:** `lamp_brightness` slider.
- **Tracking on/off:** Enter (with a policy or `--jacobian`: pauses and resumes it).
- **Sleep / wake / scan:** F8 / F9 / F10 (hold fn on a Mac).
- **Load a pose:** Simulation → Key.
- **Look through the head camera:** Rendering → Camera → `rgb_cam`.
- **Show sensor marker points:** press 4.

### demo/sensor\_dashboard.py (plain `python`)

One window with six panels: scene, RGB with detection, depth, IR + dots, lidar, telemetry. Keys (click the window first): `t` tracking, `]`/`[` brightness, `m` target moving/still, space pause, `q` quit. `--save N` writes N frames as PNG instead of opening a window.

## 7. Config reference

All Layer 1 settings live in `configs/layer1_gaze.yaml`. To try a change, copy the file (for example to `configs/layer1_gaze_accel.yaml`), edit the copy and train with `--config`. That way every experiment keeps its own config.

### run

| Key | Value | Meaning |
| --- | --- | --- |
| `name` | layer1\_gaze | Prefix of the run folder |
| `seed` | 0 | Random seed |
| `total_timesteps` | 3,000,000 | Training length in environment steps |
| `n_envs` | 10 | Parallel environments (M3 Pro: leave 1–2 cores free) |
| `checkpoint_every` | 250,000 | Steps between snapshots |

### env.kwargs

| Key | Value | Meaning |
| --- | --- | --- |
| `frame_skip` | 10 | Physics steps per action (500 Hz → 50 Hz) |
| `episode_seconds` | 10.0 | Episode length |
| `reward.track` | 1.0 | Weight of the sharp tracking term |
| `reward.sigma` | 0.25 | Width of the sharp term (rad); smaller demands more precision |
| `reward.coarse` | 0.5 | Weight of the dense tracking term |
| `reward.smooth` | 0.50 | Penalty on action changes |
| `reward.energy` | 0.05 | Penalty on mechanical power |
| `reward.base` | 0.05 | Penalty on base turning speed |
| `reward.collision` | 1.0 | Penalty per step with any contact |
| `reward.limit` | 0.05 | Penalty per joint near its limit |
| `target.radius` | \[0.4, 0.9\] | Target distance from the base (m) |
| `target.azimuth_deg` | \[−100, 100\] | Target angle around the base |
| `target.height` | \[0.25, 0.55\] | Target height (m) |
| `target.mode_probs` | smooth 0.5, still 0.1, jumps 0.25, drift 0.15 | Share of each motion mode |

**Optional smoothing settings** (off by default, because neither beat run 3 in a single-seed test; see section 8):

| Key | Default | Tried | Meaning |
| --- | --- | --- | --- |
| `action_filter` | 0.0 | 0.3 (run 4) | Blends each command with the previous one: applied = f · previous + (1 − f) · new |
| `reward.accel` | 0.0 | 1e-4 (run 4) | Penalty on the sum of squared joint accelerations |
| `reward.arm` | 0.0 | 0.3 (run 5) | Penalty on shoulder and elbow speed: aim with the head, move the arm only when needed |

### curriculum

| Key | Value | Meaning |
| --- | --- | --- |
| `start_speed`, `end_speed` | 0.3 → 1.0 | Target speed scale |
| `penalty_start` | 0.1 | Penalty scale at the start (rises to 1.0) |
| `ramp_fraction` | 0.5 | Share of training over which both ramp |

### ppo

| Key | Value | Meaning |
| --- | --- | --- |
| `learning_rate` | 3e-4 | Optimizer step size |
| `n_steps` | 1024 | Steps per environment per update (10,240 per update with 10 envs) |
| `batch_size` | 2048 | Minibatch size |
| `n_epochs` | 10 | Passes over each batch |
| `gamma` | 0.99 | Discount factor (horizon about 2 s) |
| `gae_lambda` | 0.95 | Advantage-estimation smoothing |
| `clip_range` | 0.2 | PPO clipping |
| `ent_coef` | 0.0 | Entropy bonus |
| `max_grad_norm` | 0.5 | Gradient clipping |
| `net_arch` | \[256, 256\] | Hidden layers (policy and value networks) |
| `activation` | tanh | Activation function |

### eval

| Key | Value | Meaning |
| --- | --- | --- |
| `every` | 100,000 | Steps between evaluations during training |
| `episodes` | 20 | Episodes per evaluation |

The reward weights in the config override the defaults in `src/jerry/envs/rewards/gaze.py`. Keep the two in step when you change the standard values.

## 8. Reading results

`evaluate.py` reports these metrics for each controller and target mode, averaged over episodes. The success targets are the Layer 1 goals.

| Metric | How it is computed | Success target |
| --- | --- | --- |
| Mean error | Average gaze error over all steps (deg) | < 5° on smooth targets |
| Median error | Median gaze error; less affected by the first seconds | — |
| Within 5° | Share of steps with gaze error below 5° | > 80 % |
| Re-acquire | After each jump, time until the error stays under 5° for 0.2 s (jumps mode only) | < 1 s |
| Jerk RMS | Root mean square of the joints' third derivative of angle (rad/s³); lower is smoother | Below the baseline |
| Energy | Sum of mechanical work, Σ | τ · q̇ |
| Return | Total reward per episode (maximum 750) | Higher is better |

### Current results (run 3, 2M steps)

|  | Jacobian baseline | Run 3 policy |
| --- | --- | --- |
| Within 5° | 38–88 % | 85–97 % |
| Median error | 2.2–7.3° | 0.7–0.9° |
| Re-acquire after a jump | 0.66 s | 0.31 s |
| Jerk | 1× | about 2–5× |
| Energy | 1× | about 3–12× |

Tracking meets every target. Smoothness and energy do not yet.

Two attempts to fix smoothness did worse than run 3. Run 4 added an action filter and an acceleration penalty; run 5 added only a shoulder/elbow speed penalty. Both dropped to 63–93 % within 5° and used more energy. Because two different fixes landed at similar results, run-to-run variance is probably large; measuring it with several seeds comes next. Run 3 stays the Layer 1 policy, and the default config reproduces it exactly. Details: `docs/experiments.md`.

### Reading a result fairly

- **Compare on the same seeds.** `evaluate.py` gives every controller the same seeds, so differences come from the controller, not the targets.
- **The baseline is strong.** It is a standard Jacobian look-at controller, but it only reacts to error, so it lags on drifting targets. The policy uses the target's velocity to anticipate.
- **Energy is partly structural.** The baseline moves only J1, J4 and J5; the policy also uses the shoulder and elbow.
- **One seed is not a result.** Before quoting numbers in an application or paper, train three seeds and report the mean and spread.

## 9. Experiment workflow and git conventions

Every experiment follows the same loop, so any result can be traced back to the code and settings that produced it.

1. **One change at a time.** Change a single thing: a reward weight, a new term, a hyperparameter. With two changes, you cannot tell which one helped.
2. **New config file** for the experiment, e.g. `configs/layer1_gaze_accel.yaml`.
3. **Trial run** (`--timesteps 100000`) to catch crashes and check that the reward rises.
4. **Full run** (3M steps); watch TensorBoard.
5. **Evaluate** with `evaluate.py --run ... --out results/layer1/runs/runN_eval`, and copy the run's `config.yaml` to `results/layer1/runs/runN_config.yaml`.
6. **Log it** in `docs/experiments.md`: what changed, the key numbers, what happened and why.
7. **Promote the best run.** If it beats the current best, copy its evaluation to `results/layer1/eval.md` and record a video.
8. **Commit.**

### What goes in git

| In git | Not in git |
| --- | --- |
| Code, configs, tests, docs | `runs/` (large; reproducible from configs) |
| `results/`: evaluation tables, experiment configs, final videos | Caches, `*.egg-info`, draft videos |

To share a trained policy, send or upload its run folder without `checkpoints/`.

### Commits

- Commit after each logical step: one experiment, one feature, one fix.
- Message: a short summary line, a blank line, then what changed and why. Example: `Layer 1: add joint-acceleration penalty (run 4)`.
- Run `pytest` before committing.

### Useful git commands

```bash
git status                 # what changed
git log --oneline          # history
git add -A && git commit   # commit everything (opens an editor for the message)
git diff configs/          # see config changes
```

To back the repo up on GitHub, create an empty repository there, then run `git remote add origin <url>` and `git push -u origin main`.

## 10. Extending to Layers 2–4

Each layer adds files and leaves earlier ones unchanged, so earlier results stay reproducible. Layer 2's first pass is built (section 12). The placeholders already exist in the repo.

| Layer | New code | New config | Builds on |
| --- | --- | --- | --- |
| 2. Personalities | `envs/mood_env.py` (`JerryMoodEnv`), `envs/rewards/style.py` | `configs/layer2_moods.yaml` | `JerryGazeEnv`: same task, plus a mood input and style reward |
| 3. Reacting to the user | `perception/` (MediaPipe, webcam → 3D target), `behavior/mood_fsm.py`, `runtime/live.py` | `configs/layer3_live.yaml` | A trained Layer 2 policy |
| 4. Still a lamp | `envs/lamp_task_env.py`, `envs/rewards/illumination.py`, `assets/mjcf/scene_desk_book.xml` | `configs/layer4_lamp.yaml` | `JerryMoodEnv` |

### Layer 2 in more detail

- **Environment:** subclass `JerryGazeEnv`. Add a one-hot mood (4 values) to the observation, sample a mood each episode, and add `style_reward(mood, state)` to the Layer 1 reward.
- **Register** it in `envs/__init__.py` (e.g. `JerryMood-v0`) and add it to the `ENVS` table in `scripts/train/train.py`.
- **Mood design notes:**
  - The head has no roll joint, so "curious" should lean in and raise the head instead of tilting.
  - Shy's "look away briefly" needs a timer or phase input, or the policy will look away constantly.
  - Excited should reward energetic motion, not tracking error.
  - Sleepy's lag is best made with a lower speed limit for that mood, not a reward.
- **Evaluation:** per mood, report head height, distance to the user, mean speed, response lag and tracking error. Those numbers show that the moods really differ.
- **Training cost:** expect about 2–4× Layer 1. Start with two very different moods.

### Layer 3 notes

The mood rules (fast approach → shy, 20 s still → sleepy, waving → excited) need hysteresis: a minimum time in each mood, and different thresholds for entering and leaving it. Otherwise one noisy detection flips the mood. Map the webcam face to a 3D target once, with a calibration step, and smooth it.

### Layer 4 notes

The light cone can reuse the lidar's ray-casting code in `sim/sensors.py`. The reward balances keeping the book region lit against glancing at the user. This is the trade-off the ELEGNT paper studies.

## 11. Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| `launch_passive requires that the Python script be run under mjpython on macOS` | A viewer script was started with `python` | Use `mjpython scripts/demo/view_live.py ...` |
| `RuntimeError: Caught an unknown exception!` when opening a viewer | The blocking viewer was started under `mjpython` | Use plain `python` for scripts that call `mujoco.viewer.launch` |
| `ModuleNotFoundError: No module named 'jerry'` | Package not installed in the active venv, or the wrong venv is active | Activate `rl`, then `pip install -e ".[dev]"` from the repo root |
| `mjpython: command not found` | MuJoCo not installed in the active venv | `pip install -e .` installs it into `rl` |
| `No module named cv2` | OpenCV missing | `pip install opencv-python` |
| Lamp face looks dark | Viewer lighting, or brightness at 0 | Use `view_live.py`; raise the `lamp_brightness` slider |
| Policy behaves randomly when loaded | Model loaded without its `vecnormalize.pkl` | Always load through `TrainedPolicy` or the scripts, which pair them |
| `FileNotFoundError: no trained model` | Wrong run folder, or training stopped before the first save | Check `runs/`; the best model appears after the first evaluation (100k steps) |
| Training reward stays negative and gaze error stays near 90° | Penalties too strong too early (the run 2 failure) | Keep `curriculum.penalty_start` low; check the coarse tracking term is on |
| Policy tracks well but jitters | Smoothness and energy penalties too weak (the run 1 failure) | Raise them gradually, or add an acceleration penalty |
| Training much slower than expected | Too many or too few environments | Use `--n-envs 10` on the M3 Pro; close heavy apps |
| Many TensorBoard runs overlap | All runs are under `runs/` | Untick runs in the TensorBoard sidebar, or point `--logdir` at one run folder |
| `pytest` fails after editing the model | A pose now collides or drifts | Check the change in `gen_model.py`; re-check poses in the viewer |

The venvs are in `~/Projects/robotics/venvs/` (seen in an earlier error message). If commands cannot find them, check with `ls ~/Projects/robotics/venvs ~/venvs`.

## 12. Layer 2: personalities

One network tracks the user in visibly different styles, chosen by a mood input. The current policy (run 4) has three moods: awake (the lamp's normal active state), curious and sleepy. Excited and shy are defined but not yet trained.

### How it works

`JerryMoodEnv` (`JerryMood-v0`, `src/jerry/envs/mood_env.py`) is the Layer 1 environment plus a mood. Each episode picks a mood from the config's `moods` list; the policy sees it as 4 extra observation numbers (one-hot, order curious, shy, excited, sleepy), 27 in total. The mood changes four things:

| Lever | Effect |
| --- | --- |
| `speed_scale` | Fraction of each motor's speed limit |
| `action_filter` | Smoothing of commands |
| `weights` | Changes to the Layer 1 reward weights |
| `style` | An extra reward describing how the mood should look |

All four moods are defined in `src/jerry/envs/rewards/style.py` (`MOOD_DEFAULTS`). Override any of them in the config under `mood_overrides`, e.g. `{sleepy: {speed_scale: 0.3}}`.

### The moods

| Mood | Looks like | Made by |
| --- | --- | --- |
| Awake | The normal active state: tracks you while holding the designed pose 1 | Reward for shoulder and elbow near pose 1 (0.6); energy weight 0.1 |
| Curious | Leans toward you, head high | Reward for the eye \~30 cm from you (1.0) and for head height (0.6); energy weight 0.2 |
| Sleepy | Droops low, slow, follows with a lag | Reward for a low head (0.5); 35 % motor speed; smoothing 0.6; tracking weights halved |
| Excited (not trained yet) | Lively, bobbing head | Reward for head speed up to 3 rad/s; no smoothness penalty |
| Shy (not trained yet) | Keeps its distance, head low, glances 15–25° past you | Reward for gazing just past you, more when close; for distance; for a low head |

The mood input is 5 numbers (curious, shy, excited, sleepy, awake), 28 observations in total. Policies trained before awake existed (run 3) used 4; their configs record this as `mood_vocab`, so they still load.

### Result (run 4, 4M steps)

|  | Neutral (Layer 1) | Awake | Curious | Sleepy |
| --- | --- | --- | --- | --- |
| Gaze error | 3.1° | 3.7° | 4.3° | 5.1° |
| Eye-to-target distance | 0.71 m | 0.54 m | **0.47 m** (leans in) | 0.61 m |
| Eye height | 0.31 m | 0.37 m | 0.38 m | **0.21 m** (droops) |
| Re-acquire after a jump | 0.31 s | **0.25 s** | 0.36 s | 0.43 s (lags) |
| Energy per episode | 2.7 J | 1.9 J | 2.5 J | **1.2 J** |
| Shoulder / elbow off pose 1 | — | **1.5° / 4.2°** | 35° / 35° | 54° / 84° |

Awake holds the designed pose within a few degrees while it tracks, re-finds the user fastest, and is smoother and cheaper than the Layer 1 policy. Getting curious right took three runs: run 1 wobbled at about 1.5 Hz (energy too cheap), run 2 fixed that but lost the personality, run 3 doubled curious's style weights and got both. Run 4 added awake. The lesson: a style reward and the energy cost must be balanced. Details: `docs/experiments.md`.

### Adding excited and shy

1. Add them to `moods:` in `configs/layer2_moods.yaml`.
2. Train, then run `evaluate_moods.py`.
3. If a mood jitters, raise its energy weight; if it looks neutral, raise its style weights. Change one thing per run.

## 13. Sleep and wake

The lamp falls asleep into a rest pose and wakes up again with lifelike keyframed animations that run on top of the learned controller. The two poses were designed with the viewer sliders: **pose 1, active** (the awake mood holds it) and **pose 2, asleep** (the rest pose). Both are saved keyframes in the model, `active` and `asleep`.

### States

| State | What happens | Light |
| --- | --- | --- |
| Awake | The policy tracks you, near pose 1 | Full |
| Falling asleep (~9.7 s) | Head droops and nods back up 3 times, each weaker → head gives up → upper arm comes down → lower arm comes to rest in pose 2 | Fades to dim |
| Asleep | Holds pose 2; does not track you | Off |
| Waking up (5 s) | Head lifts → looks left, then right, as if checking where it is → arm rises to pose 1 → resumes tracking | Fades up |
| Waking up fast (0.7 s) | Straight back to pose 1 | Back to full |

### Triggers

| Trigger | Effect |
| --- | --- |
| F8 | Falls asleep (from awake or while waking) |
| F9, or moving any Control slider (joint, brightness, mood), while falling asleep | Fast wake-up |
| F9, or moving any Control slider, while asleep | Slow wake-up |
| F10 while awake | Scan: rises, turns a slow full circle, builds a workspace map in `results/scans/` (F9 stops it) |
| 30 s with no activity | Falls asleep by itself. Activity = the ball moved more than 2 cm, a key was pressed, any Control slider moved, or the viewer camera moved |
| You move, after it fell asleep by itself | Wakes up: fast if still dozing off, slow if asleep. After F8, only F9 wakes it |

The base keeps its heading, so the lamp falls asleep facing where it was looking. All motion uses smootherstep easing, which starts and stops each move with zero speed and acceleration, so nothing jerks.

### Where it lives

- `src/jerry/behavior/sleep.py`: the poses, the animations and the `SleepController` state machine. Change timings or keyframes there.
- `src/jerry/runtime/live.py`: `LampRuntime` runs the behaviour and the policy together, used by the viewer and the demo video.
- `tests/test_sleep.py`: timing, every transition, and a physics test that the animations reach the poses without collisions.

The animations are keyframed, not learned. A fixed, designed motion is what keyframes are for, and these keyframes can later serve as motion references for learned style (the motion-prior idea from Coros's work).

## 14. Status and next steps

Layers 1 and 2 are delivered, and Layer 3 has started with the sleep/wake behaviour. The Layer 2 policy (run 4) has three moods; awake holds the designed active pose while tracking, and is smoother and more efficient than the Layer 1 policy. The repo has 9 commits and 41 passing tests.

- [ ] Unpack the repo on the Mac and confirm `pytest` passes (41 tests).
- [ ] Try it live: `mjpython scripts/demo/view_live.py --policy models/layer2_moods`; press F8 and F9, and leave everything still for 30 s.
- [ ] Three seeds of each layer's config for the application (mean ± std).
- [ ] Layer 2: add excited and shy, balancing style weights against energy.
- [ ] Layer 3: webcam perception (MediaPipe) and the mood rules; plug the sleep/wake triggers into real user activity.
- [ ] Layer 4: proposed as summer research in the ETH SSRF application.

Related documents in the repo: `docs/design.md` (robot design), `docs/experiments.md` (experiment log), `README.md` (summary).
