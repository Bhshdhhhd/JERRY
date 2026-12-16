# JERRY

**Just Evolving, Rewiring and Recognising You**: an expressive desk-lamp companion robot whose motor
control is learned with reinforcement learning (PPO) in MuJoCo.

JERRY is a 5-joint articulated desk lamp with a camera head. It follows the person at the desk with its
gaze, moves with a recognisable mood (awake, curious, sleepy), falls asleep when left alone and wakes up when
you come back, and can scan the desk around it to build a 3D map of where it is safe to move. Every learned
behaviour is measured against a classical Jacobian controller on the same tests.

![JERRY tracking the user in the desk scene with the Layer 2 "awake" policy](docs/media/tracking_desk.png)

**Demo videos:** [gaze tracking on four target motions](results/videos/layer1_policy.mp4) ·
[moods on the same target](results/videos/layer2_moods.mp4) ·
[falling asleep and waking up](results/videos/sleep_wake_demo.mp4) ·
[360° scan building the workspace map](results/videos/scan_demo.mp4)

| Layer | What it adds | Status |
|---|---|---|
| 1. Gaze tracking | A PPO policy keeps the head's gaze on a moving target | ✅ Done |
| 2. Moods | One network, several styles chosen by a mood input | 🟡 awake, curious, sleepy done; shy, excited planned |
| 3. Reacting to the user | Sleep/wake behaviour, 360° scan and workspace map, webcam perception | 🟡 sleep/wake and scan done; webcam planned |
| 4. Still a lamp | Keep the desk lit while glancing at the user | ⬜ Planned |

The full plan, with the acceptance criteria for each milestone, is in [docs/ROADMAP.md](docs/ROADMAP.md).

## Highlights

- **Gaze tracking (Layer 1).** Median gaze error 0.7–0.9° and 85–97 % of the time within 5° across four
  target motions. A target that jumps is found again in 0.31 s. The Jacobian baseline manages 2.2–7.3°,
  38–88 % and 0.66 s on the same tests.
- **Moods (Layer 2).** A single policy tracks in three measurably different styles: *awake* holds an upright
  posture, *curious* leans in (0.47 m from the user against 0.54 m), and *sleepy* keeps its head low
  (0.21 m) and uses 38 % less energy than awake.
- **Lifelike sleep and wake.** Over about 10 s the head droops and nods back 3–4 times, gives up, then the
  arm folds down and the light fades. Waking up, it lifts its head, looks left and right, then rises.
  It dozes off after 30 s of no activity and wakes up when you move or touch a control.
- **Scan and workspace map.** A slow 360° turn records depth frames and builds a 2 cm voxel map
  (free / obstacle / desk / unknown), a point cloud and a top-down image. `pose_is_safe()` then checks
  whether any body pose would hit something. In tests it missed no real collision in 500 random poses.
- **Engineered as software.** Installable package, Gymnasium environments, configs, 55 automated tests,
  released policies, and a log of every training run including the failed ones.

## Quick start

Needs Python 3.10+ (developed on Python 3.11, macOS on Apple silicon; also tested on Linux).

```bash
git clone https://github.com/Bhshdhhhd/JERRY.git && cd JERRY
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
make test            # 55 tests, under a minute
make demo            # live viewer: desk scene, trained mood policy
```

`make demo` runs `mjpython scripts/demo/view_live.py --scene desk --policy models/layer2_moods`. On macOS
the interactive viewer needs `mjpython`, which comes with the `mujoco` package. `make help` lists every command.

### Controls in the live viewer

| Input | What happens |
|---|---|
| Drag the target ball (double-click it, then Ctrl + right-drag) | JERRY follows it with its gaze |
| **Enter** | Pause or resume the policy. While paused, the joint sliders move the lamp |
| **F8** | Fall asleep (about 10 s) |
| **F9** | Wake up: slow (5 s) if asleep, fast if still dozing off |
| **F10** | Scan: a slow 360° turn that saves a workspace map to `results/scans/` |
| Any control slider | Counts as activity and wakes JERRY, even halfway through falling asleep |
| Nothing for 30 s | JERRY dozes off by itself; moving the ball wakes it |

On a Mac keyboard, hold **fn** for the F-keys, and click inside the 3D view first. The overlay shows joint
angles and torques, gaze error, brightness, the behaviour state, and the current mood (what JERRY is doing
right now). The sensor strip shows the RGB camera, depth, IR with dots, and a simulated lidar.

## Comparing with the Jacobian baseline

The baseline (`src/jerry/controllers/jacobian.py`) is a resolved-rate look-at controller: damped least
squares on the base, head-pitch and head-pan joints, with the shoulder and elbow held still. It produces the
same normalised actions as the policies and obeys the same motor speed limits, so the comparison is like for like.

```bash
make demo-jacobian      # watch the baseline live (mjpython scripts/demo/view_live.py --jacobian --moving)
make demo-layer1        # watch the Layer 1 policy on the same moving target
make eval-layer1        # both on the same seeds -> results/layer1/eval.md
python scripts/record/record_gaze.py --jacobian      # video of the baseline -> results/videos/
```

Layer 1 results (10 episodes per target motion, seeds 0–9, same for both controllers):

| Target motion | Controller | Median error | Within 5° | Re-acquire | Energy (10 s) | Jerk RMS |
|---|---|---|---|---|---|---|
| smooth | Jacobian | 2.9° | 88 % | – | 0.57 J | 91 |
| | **PPO policy** | **0.9°** | **97 %** | – | 2.20 J | 355 |
| still | Jacobian | 2.2° | 87 % | – | 0.18 J | 66 |
| | **PPO policy** | **0.9°** | **97 %** | – | 2.16 J | 343 |
| jumps | Jacobian | 3.0° | 67 % | 0.66 s | 1.37 J | 247 |
| | **PPO policy** | **0.7°** | **85 %** | **0.31 s** | 3.73 J | 533 |
| drift | Jacobian | 7.3° | 38 % | – | 0.35 J | 66 |
| | **PPO policy** | **0.8°** | **97 %** | – | 2.32 J | 347 |

The policy's median error is 2–9× lower and it re-acquires twice as fast. It is not more efficient: it uses roughly
3–12× more energy and moves more jerkily than the baseline. Smoothness is where the learned controllers still
have room to improve (see the roadmap).

Layer 2 results per mood (`results/layer2/eval.md`):

| Mood | Gaze error | Eye–target distance | Eye height | Energy (10 s) | Jerk RMS |
|---|---|---|---|---|---|
| Layer 1 policy (no mood) | 3.1° | 0.71 m | 0.31 m | 2.70 J | 411 |
| awake | 3.7° | 0.54 m | 0.37 m | 1.89 J | 302 |
| curious | 4.3° | 0.47 m | 0.38 m | 2.53 J | 303 |
| sleepy | 5.1° | 0.61 m | 0.21 m | 1.17 J | 53 |

## How it works

### The robot

The model is [`assets/mjcf/jerry.xml`](assets/mjcf/jerry.xml), generated by
[`scripts/tools/gen_model.py`](scripts/tools/gen_model.py). It has a bell-shaped shade with a flat glowing
face, round joint motors, and a 30 mm sensor window holding an RGB camera, an IR camera, a dot projector and
a flood illuminator. The light is dimmable.

| Joint | Motion | Range |
|---|---|---|
| J1 | Base yaw (turntable) | Continuous |
| J2 | Shoulder pitch | −85° to +85° |
| J3 | Elbow pitch | 5° to 175° |
| J4 | Head pitch | 5° to 115° |
| J5 | Head pan about the neck | −90° to +90° |

### Learning (Layers 1–2)

| | |
|---|---|
| Environments | `JerryGaze-v0` and `JerryMood-v0` (Gymnasium) in [`src/jerry/envs/`](src/jerry/envs/) |
| Timing | Physics at 500 Hz, policy at 50 Hz, 10 s episodes |
| Observation (23) | Base angle as sin/cos, the other 4 joint angles, 5 joint speeds, the target's direction, distance and velocity in the head frame, the previous action; Layer 2 adds a 5-way mood one-hot (28) |
| Action | 5 joint-speed commands in [−1, 1], limited by each motor's top speed |
| Reward | `exp(−(θ/0.25)²)` + a dense term `0.5(1 − θ/π)`, minus penalties for jerky actions, energy, base motion, collisions and joint limits; Layer 2 adds a style reward per mood |
| Training | PPO (Stable-Baselines3) with observation normalisation; curriculum: target speed and penalty strength ramp up over the first half of training |

What worked, what failed and why (Layer 1 runs 1–5, Layer 2 runs 1–4) is written up in
[docs/experiments.md](docs/experiments.md).

### Behaviour (Layer 3)

[`src/jerry/behavior/sleep.py`](src/jerry/behavior/sleep.py) is a state machine with these states: awake,
falling asleep, asleep, waking up (slow or fast) and scanning. While JERRY is awake, the learned policy
drives the joints. During every transition a keyframe animation with smooth easing drives them instead, and
the light follows. [`src/jerry/runtime/live.py`](src/jerry/runtime/live.py) (`LampRuntime`) runs this at 50 Hz,
picks the policy for the current mood, and treats any slider movement as user activity.

### Workspace map (Layer 3)

```python
from jerry.perception.workspace_map import WorkspaceMap, RobotSampler
wm = WorkspaceMap.load("results/scans/scan_<time>/map.npz")
safe, info = wm.pose_is_safe(RobotSampler(model), q, margin=0.02)   # q = 5 joint angles (rad)
```

Run a scan with F10 in the viewer, or headless with `make scan`. Use the desk scene (`--scene desk`),
which has a book, a mug, a monitor, a plant and a laptop to map.

## Training and evaluation

```bash
make train-layer1     # python scripts/train/train.py --config configs/layer1_gaze.yaml   -> runs/
make train-layer2     # python scripts/train/train.py --config configs/layer2_moods.yaml  -> runs/
make eval-layer1      # Jacobian baseline vs Layer 1 policy  -> results/layer1/eval.md
make eval-layer2      # every mood vs the Layer 1 policy      -> results/layer2/eval.md
make videos           # demo videos                           -> results/videos/
tensorboard --logdir runs
```

Each training run writes `runs/<name>_<date>_s<seed>/`, which holds the config, checkpoints, the best model,
the observation normaliser and TensorBoard logs. To use your own run, pass its folder to `--policy` or `--run`.
The released policies in [`models/`](models/) are described in [models/README.md](models/README.md).
`bash scripts/train/train_seeds.sh` trains and evaluates several seeds and summarises them.

## Repository layout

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

`runs/` (training output) and `results/scans/` are created when needed and kept out of git.

## Documentation

| Document | Contents |
|---|---|
| [docs/ROADMAP.md](docs/ROADMAP.md) | Goal, architecture, milestones with acceptance criteria, evaluation protocol, next steps, risks |
| [docs/design.md](docs/design.md) | Mechanical and sensor design of the lamp |
| [docs/experiments.md](docs/experiments.md) | Every training run: what changed, what happened, why |
| [docs/MANUAL.md](docs/MANUAL.md) | Full manual: setup, every script and option, config reference, troubleshooting |
| [models/README.md](models/README.md) | The released policies and how to reproduce them |
| [CHANGELOG.md](CHANGELOG.md) | Version history |

## Limitations

- Simulation only: no hardware yet, so nothing here is validated on real motors.
- Results come from a single training seed per configuration. A multi-seed check is the next step.
- The learned controllers track better than the baseline but use more energy and move more jerkily.
- The Layer 1 policy tracks from a leaned-back posture, so the demos use the Layer 2 "awake" mood instead.
- Shy and excited moods, webcam perception and the lamp task are not implemented yet.

## Author

Abhay Mallik, B.Tech Computer Science and Engineering, Rishihood University (Newton School of Technology).

## License

MIT, see [LICENSE](LICENSE).
