# Experiment log

## Layer 1: gaze tracking

All runs: PPO (Stable-Baselines3), 2,000,000 steps, 2 parallel environments (cloud CPU, ~25-27 min each),
seed 0. Evaluation: 10 episodes per target mode, seeds 0-9, same seeds for the Jacobian baseline.
Configs and full tables: `results/layer1/runs/`.

## Summary

| Run | Change | Within 5 deg | Median error | Re-acquire after jump | Jerk vs baseline | Energy vs baseline | Verdict |
|---|---|---|---|---|---|---|---|
| Baseline | Jacobian look-at controller | 38-88 % | 2.2-7.3 deg | 0.66 s | 1x | 1x | reference |
| 1 | smooth 0.10, energy 0.01 | 81-95 % | 1.7-2.1 deg | 0.39 s | ~10-15x | ~20-35x | tracks well, jittery |
| 2 | smooth 0.50, energy 0.05 (from step 0) | 0 % | ~97 deg | - | - | - | failed to learn |
| 3 | + dense term 0.5(1 - theta/pi), penalties ramp 10 % -> 100 % | **85-97 %** | **0.7-0.9 deg** | **0.31 s** | ~2-5x | ~3-12x | **best: the Layer 1 policy** |
| 4 | run 3 + action filter 0.3 + acceleration penalty 1e-4 | 67-93 % | 1.0-2.0 deg | 0.68 s | ~2.5-7x | ~5-15x | worse than run 3 |
| 5 | run 3 + shoulder/elbow speed penalty 0.3 (one change) | 63-93 % | 2.3-3.6 deg | 0.83 s | ~2.5-7x | ~5-13x | worse than run 3 |

## Notes

**Run 1.** The policy beat the baseline on every tracking metric, but the energy penalty was negligible
(~0.012 per step against up to 1.0 for tracking), so jitter cost almost nothing.

**Run 2.** Raising the penalties from the first step stopped learning entirely. The sharp tracking term
exp(-(theta/0.25)^2) is ~0 when the head points far from the target, so early exploration earned nothing
but cost penalties; the policy settled into moving little. Classic sparse-reward + strong-penalty failure.

**Run 3.** Standard fix: a dense tracking term that rewards any improvement, plus a penalty curriculum
(penalties at 10 % strength, ramped to 100 % over the first half of training, alongside the target-speed
curriculum). Learning was stable and the evaluation return was still rising at 2M steps (663 of a
maximum 750).

**Run 4.** Aimed at the jitter: an action filter (each command blended 30 % with the previous one) and a
penalty on joint acceleration, sized so run 3's motion would cost ~0.075 per step. Early learning slowed
(evaluation return 150 at 700k steps against 511 for run 3) and did not recover within 2M steps. Two
changes at once, so the cause cannot be separated.

**Run 5.** One change from run 3: a speed penalty on the shoulder and elbow, because measurements showed
most of run 3's excess acceleration came from those joints (the baseline never moves them). Also worse
than run 3, by a similar margin to run 4.

**Conclusion so far.** Runs 4 and 5 used different fixes but landed at similar, worse results. That points
to large run-to-run variance as well as the changes themselves: with one seed per configuration, how much
of run 3's lead is luck is unknown. Run 3 stays the Layer 1 policy; the config reproduces it (checked: the
current code reproduces its evaluation table exactly). The run 4 and 5 options remain in the code, off by
default (`action_filter`, `reward.accel`, `reward.arm`).

## Open issues and next steps

1. **Seeds first.** Train run 3's config with three seeds at 3M steps (`bash scripts/train/train_seeds.sh`,
   ~10-15 min per seed on the M3 Pro) and report mean +/- std. This measures the run-to-run variance and
   shows whether run 3 is typical.
2. **Then smoothness.** Smoothness and energy are still above the baseline, partly for a structural
   reason: the baseline moves only J1, J4 and J5, while the policy also uses the shoulder and elbow.
   Re-test the run 4/5 options with several seeds and longer training, one change at a time.
3. **Robustness for the real lamp.** Randomize masses, motor gains and action delay.


## Layer 2: one policy, many personalities

All runs: `configs/layer2_moods.yaml` (JerryMood-v0, Layer 1 run 3 settings underneath), moods curious and
sleepy, PPO, 3,000,000 steps, 2 environments (cloud CPU, ~36 min each), seed 0. Evaluation
(`scripts/eval/evaluate_moods.py`): 10 episodes x 3 target motions (smooth, still, jumps) per mood, same seeds
for every mood, with the Layer 1 run 3 policy as a neutral reference. Configs and tables:
`results/layer2/runs/`.

| Run | Change | Curious: eye-to-target / eye height / head speed / energy | Sleepy: eye height / energy | Verdict |
|---|---|---|---|---|
| neutral | Layer 1 run 3 | 0.71 m / 0.31 m / 0.36 rad/s / 2.7 J | 0.31 m / 2.7 J | reference |
| 1 | moods as designed | 0.52 m / 0.37 m / **3.57 rad/s** / **16.9 J** | 0.20 m / 1.2 J | curious wobbles |
| 2 | curious energy weight 0.05 -> 0.2 | 0.65 m / 0.31 m / 0.56 rad/s / 3.1 J | 0.21 m / 1.7 J | calm but bland |
| 3 | + curious style weights x2 (lean-in 1.0, head-high 0.6) | **0.46 m / 0.40 m / 0.57 rad/s / 2.8 J** | **0.23 m / 1.05 J** | **distinct and smooth: the Layer 2 policy** |

**Run 1.** Both moods learned their styles, but curious's head pitch swung at ~3.3 rad/s and reversed
~3 times a second on a still target (a ~1.5 Hz wobble). The energy penalty (~0.09 per step) was small next
to the lean-in and head-high rewards. Same failure as Layer 1 run 1.

**Run 2.** Raising curious's energy weight removed the wobble, but the style rewards were now too weak to
pay for: curious's height matched neutral and it barely leaned in.

**Run 3.** Doubling curious's style weights restored the personality while keeping the energy cost.
Curious leans closest (0.46 m) with the head highest (0.40 m); sleepy droops (0.23 m) and uses the least
energy (1.05 J). On a still target both hold steady (no joint reverses more than 0.3 times a second).
Tracking stays good: gaze error 5.3 deg (curious), 4.2 deg (sleepy), against 3.1 deg neutral.

**Lesson.** A style term and the energy cost must be balanced: too little energy cost and the style is
bought with jitter; too much and the policy settles for the cheapest, neutral behaviour.

### Run 4: the awake mood (the lamp's normal active state)

The user designed two poses with the viewer sliders: **pose 1, active** (shoulder -0.475, elbow 1.4,
head pitch 0.916 rad) and **pose 2, asleep** (shoulder -1.17, elbow 2.6, head pitch 0.627 rad). Run 4
adds an `awake` mood: track the user while holding the shoulder and elbow near pose 1 (dense posture
reward 0.6, energy weight 0.1). Trained awake + curious + sleepy together, 4M steps (~50 min).

| Mood | Gaze err | Eye-target | Eye height | Re-acquire | Energy | Jerk | Shoulder/elbow off pose 1 |
|---|---|---|---|---|---|---|---|
| neutral (Layer 1) | 3.1 deg | 0.71 m | 0.31 m | 0.31 s | 2.70 J | 411 | - |
| **awake** | 3.7 deg | 0.54 m | 0.37 m | **0.25 s** | **1.89 J** | **302** | **1.5 / 4.2 deg** |
| curious | 4.3 deg | 0.47 m | 0.38 m | 0.36 s | 2.53 J | 303 | 35 / 35 deg |
| sleepy | 5.1 deg | 0.61 m | 0.21 m | 0.43 s | 1.17 J | 53 | 54 / 84 deg |

Awake holds the designed pose within a few degrees while tracking, re-finds the user fastest, and is
smoother and cheaper than the Layer 1 policy. Curious and sleepy keep their styles (curious is calmer
than in run 3: jerk 303 vs 509). No mood reverses direction more than 0.6 times a second on a still
target. **Run 4 is the Layer 2 policy.**

The sleep/wake behaviour (falling asleep into pose 2, waking up) is keyframed, not learned:
`src/jerry/behavior/sleep.py`, demo in `results/videos/sleep_wake_demo.mp4`.

### Tracking posture check (16 Dec)

The wanted tracking posture is upright: shoulder about −32°, elbow 80°, head pitch 56°. Five episodes
(smooth ×3, jumps, figure-of-eight), all started from that pose:

| Controller | Gaze error (mean) | Shoulder | Elbow | Head pitch | Shoulder off the wanted pose |
|---|---|---|---|---|---|
| Layer 1 run 3 | 1.2° | −85° | 86° | 5° | 53° |
| Layer 1 + pull towards the pose (gain 0.05 per step) | 0.9° | −83° | 84° | 5° | 50° |
| Layer 1 + pull (gain 0.15) | 6.8° | −72° | 80° | 5° | 39° |
| Layer 1 with shoulder and elbow locked | 37.8° | −32° | 80° | 48° | 0° |
| **Layer 2 run 4, awake** | 2.6° | −29° | 79° | 49° | 4° |

Layer 1 learned to track from a leaned-back posture with the shoulder at its limit, and it fights any
correction: a pull either barely changes the posture or ruins tracking. Locking the arm breaks it entirely.
Layer 2's awake mood, which has a posture term, already tracks from the wanted pose. **The live demos
therefore use `models/layer2_moods` (awake) for tracking.**

### Next steps
1. Three seeds of run 4's config to check the result is typical (`bash scripts/train/train_seeds.sh configs/layer2_moods.yaml`;
   then `evaluate_moods.py` per run).
2. Add excited and shy (already defined in `style.py`; add them to `moods:` in the config) and retrain.
   The one-hot input has room for all five moods already.
   Expect the same balancing of style weights against energy.
3. Curious re-acquires a jumped target more slowly (0.57 s) than neutral (0.31 s); the design said "quick".
   A small reward for fast re-acquisition in curious mood could fix it.
