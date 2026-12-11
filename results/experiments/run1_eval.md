# Layer 1 evaluation

Policy: `runs/layer1_check_20261212-0046_s0/best/best_model.zip`  
10 episodes per target mode, seeds 0-9, 10 s each.

| Controller | Target | Mean err (deg) | Median err (deg) | Within 5 deg (%) | Re-acquire (s) | Jerk RMS (rad/s^3) | Energy (J) | Return |
|---|---|---|---|---|---|---|---|---|
| scripted baseline | smooth | 5.0 | 2.9 | 88 | - | 91 | 0.57 | 451 |
| scripted baseline | still | 3.2 | 2.2 | 87 | - | 66 | 0.18 | 440 |
| scripted baseline | jumps | 10.2 | 3.0 | 67 | 0.66 | 247 | 1.37 | 371 |
| scripted baseline | drift | 7.9 | 7.3 | 38 | - | 66 | 0.35 | 373 |
| RL policy | smooth | 2.5 | 1.8 | 95 | - | 1061 | 12.29 | 429 |
| RL policy | still | 2.5 | 1.7 | 94 | - | 1025 | 12.18 | 431 |
| RL policy | jumps | 7.9 | 2.1 | 81 | 0.39 | 1330 | 17.82 | 370 |
| RL policy | drift | 2.6 | 2.0 | 95 | - | 1014 | 12.55 | 426 |
