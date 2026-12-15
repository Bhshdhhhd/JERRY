# Released policies

Trained PPO policies that ship with the repo, so the demos run without training. Each folder has the
network (`model.zip`, Stable-Baselines3 PPO), the observation normaliser (`vecnormalize.pkl`) and the
exact config it was trained with (`config.yaml`). Load one with
`jerry.utils.policy.TrainedPolicy("models/<name>")`, or pass the folder to any script's `--policy` / `--run`.

| Folder | Layer | Environment | Training run | Steps | Inputs → outputs |
|---|---|---|---|---|---|
| `layer2_moods/` | 2: moods | `JerryMood-v0` | `layer2_run4` (best checkpoint at 2.8M of 4M steps) | 4M | 28 observations (23 + mood one-hot) → 5 joint-speed actions |
| `layer1_gaze/` | 1: gaze tracking | `JerryGaze-v0` | `layer1_run3` (best checkpoint at 2M steps) | 2M | 23 observations → 5 joint-speed actions |

Both were trained with seed 0 and 2 parallel environments on a cloud CPU.

## layer2_moods (the default for demos)

One network, three moods, chosen by the mood input:

| Mood | Gaze error | Eye–target distance | Eye height | Energy (10 s) | Character |
|---|---|---|---|---|---|
| awake | 3.7° | 0.54 m | 0.37 m | 1.89 J | Tracks from an upright "active" posture (shoulder ≈ −29°, elbow ≈ 79°) |
| curious | 4.3° | 0.47 m | 0.38 m | 2.53 J | Leans in towards the user |
| sleepy | 5.1° | 0.61 m | 0.21 m | 1.17 J | Head low, slow and smooth |

`shy` and `excited` are defined in `src/jerry/envs/rewards/style.py` but not trained yet.
Full table: [`results/layer2/eval.md`](../results/layer2/eval.md).

## layer1_gaze

Pure gaze tracking. It is the most precise policy (median error 0.7–0.9°, 85–97 % of the time within 5°,
re-acquires a jumped target in 0.31 s), but it learned to track from a leaned-back posture with the
shoulder at its −85° limit. For that reason `layer2_moods` (awake) is the default in the demos.
Full table against the Jacobian baseline: [`results/layer1/eval.md`](../results/layer1/eval.md).

## Reproducing

```bash
python scripts/train/train.py --config configs/layer1_gaze.yaml     # -> runs/layer1_gaze_<date>_s0/
python scripts/train/train.py --config configs/layer2_moods.yaml    # -> runs/layer2_moods_<date>_s0/
```

Training output goes to `runs/` (not in git). Copy `best/best_model.zip` and `best/vecnormalize.pkl` from
a run into a folder here (as `model.zip` and `vecnormalize.pkl`, with its `config.yaml`) to release it.
