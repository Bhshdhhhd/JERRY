# Layer 1 experiment log

All runs: PPO (Stable-Baselines3), 2,000,000 steps, 2 parallel environments (cloud CPU, ~25 min each),
seed 0. Evaluation: 10 episodes per target mode, seeds 0-9, same seeds for the scripted baseline.
Configs and full tables: `results/experiments/`.

## Summary

| Run | Change | Within 5 deg | Median error | Re-acquire after jump | Jerk vs baseline | Energy vs baseline | Verdict |
|---|---|---|---|---|---|---|---|
| Baseline | Jacobian look-at controller | 38-88 % | 2.2-7.3 deg | 0.66 s | 1x | 1x | reference |
| 1 | smooth 0.10, energy 0.01 | 81-95 % | 1.7-2.1 deg | 0.39 s | ~10-15x | ~20-35x | tracks well, jittery |
| 2 | smooth 0.50, energy 0.05 (from step 0) | 0 % | ~97 deg | - | - | - | failed to learn |
| 3 | + dense term 0.5(1 - theta/pi), penalties ramp 10 % -> 100 % | **85-97 %** | **0.7-0.9 deg** | **0.31 s** | ~2-5x | ~3-12x | best so far |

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

## Open issues and next steps

1. **Smoothness and energy are still above the baseline.** Part of this is structural: the baseline
   moves only J1, J4 and J5, while the policy also uses the shoulder and elbow. Next: the full 3M-step
   run on 10 environments, then, if needed, a joint-acceleration penalty or a light action filter.
2. **Seeds.** Report three seeds (mean and spread) for the final result.
3. **Robustness for the real lamp.** Randomize masses, motor gains and action delay.
