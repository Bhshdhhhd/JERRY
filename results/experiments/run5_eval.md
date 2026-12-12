# Layer 1 evaluation

Policy: `runs/layer1_run5_20261212-1908_s0/best/best_model.zip`  
10 episodes per target mode, seeds 0-9, 10 s each.

| Controller | Target | Mean err (deg) | Median err (deg) | Within 5 deg (%) | Re-acquire (s) | Jerk RMS (rad/s^3) | Energy (J) | Return |
|---|---|---|---|---|---|---|---|---|
| scripted baseline | smooth | 5.0 | 2.9 | 88 | - | 91 | 0.57 | 691 |
| scripted baseline | still | 3.2 | 2.2 | 87 | - | 66 | 0.18 | 685 |
| scripted baseline | jumps | 10.2 | 3.0 | 67 | 0.66 | 247 | 1.37 | 601 |
| scripted baseline | drift | 7.9 | 7.3 | 38 | - | 66 | 0.35 | 611 |
| RL policy | smooth | 3.8 | 2.3 | 93 | - | 443 | 4.25 | 576 |
| RL policy | still | 4.1 | 2.3 | 93 | - | 465 | 4.25 | 578 |
| RL policy | jumps | 13.3 | 3.6 | 63 | 0.83 | 630 | 10.08 | 426 |
| RL policy | drift | 4.4 | 2.6 | 88 | - | 464 | 4.68 | 563 |
