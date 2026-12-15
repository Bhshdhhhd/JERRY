# Layer 1 evaluation

Policy: `runs/layer1_run4_20261212-1840_s0/best/best_model.zip`  
10 episodes per target mode, seeds 0-9, 10 s each.

| Controller | Target | Mean err (deg) | Median err (deg) | Within 5 deg (%) | Re-acquire (s) | Jerk RMS (rad/s^3) | Energy (J) | Return |
|---|---|---|---|---|---|---|---|---|
| Jacobian baseline | smooth | 5.5 | 3.1 | 88 | - | 79 | 0.56 | 686 |
| Jacobian baseline | still | 3.2 | 2.2 | 87 | - | 61 | 0.18 | 684 |
| Jacobian baseline | jumps | 10.3 | 3.0 | 67 | 0.65 | 220 | 1.35 | 590 |
| Jacobian baseline | drift | 7.9 | 7.3 | 38 | - | 61 | 0.35 | 609 |
| RL policy | smooth | 3.5 | 1.2 | 93 | - | 430 | 5.02 | 578 |
| RL policy | still | 4.2 | 1.0 | 92 | - | 426 | 4.97 | 582 |
| RL policy | jumps | 13.6 | 2.0 | 67 | 0.68 | 627 | 10.45 | 399 |
| RL policy | drift | 4.8 | 1.7 | 91 | - | 470 | 5.76 | 554 |
