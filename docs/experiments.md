# Layer 1 experiment log

All runs: PPO (Stable-Baselines3), 2,000,000 steps, 2 parallel environments (cloud CPU, ~25-27 min each),
seed 0. Evaluation: 10 episodes per target mode, seeds 0-9, same seeds for the scripted baseline.
Configs and full tables: `results/experiments/`.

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

1. **Seeds first.** Train run 3's config with three seeds at 3M steps (`bash scripts/train_seeds.sh`,
   ~10-15 min per seed on the M3 Pro) and report mean +/- std. This measures the run-to-run variance and
   shows whether run 3 is typical.
2. **Then smoothness.** Smoothness and energy are still above the baseline, partly for a structural
   reason: the baseline moves only J1, J4 and J5, while the policy also uses the shoulder and elbow.
   Re-test the run 4/5 options with several seeds and longer training, one change at a time.
3. **Robustness for the real lamp.** Randomize masses, motor gains and action delay.
