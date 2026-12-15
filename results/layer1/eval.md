# Layer 1 evaluation

Policy: `models/layer1_gaze/model.zip (training run layer1_run3)`  
10 episodes per target mode, seeds 0-9, 10 s each.

| Controller | Target | Mean err (deg) | Median err (deg) | Within 5 deg (%) | Re-acquire (s) | Jerk RMS (rad/s^3) | Energy (J) | Return |
|---|---|---|---|---|---|---|---|---|
| Jacobian baseline | smooth | 5.0 | 2.9 | 88 | - | 91 | 0.57 | 692 |
| Jacobian baseline | still | 3.2 | 2.2 | 87 | - | 66 | 0.18 | 685 |
| Jacobian baseline | jumps | 10.2 | 3.0 | 67 | 0.66 | 247 | 1.37 | 603 |
| Jacobian baseline | drift | 7.9 | 7.3 | 38 | - | 66 | 0.35 | 611 |
| RL policy | smooth | 1.7 | 0.9 | 97 | - | 355 | 2.20 | 675 |
| RL policy | still | 1.9 | 0.9 | 97 | - | 343 | 2.16 | 675 |
| RL policy | jumps | 5.7 | 0.7 | 85 | 0.31 | 533 | 3.73 | 615 |
| RL policy | drift | 2.0 | 0.8 | 97 | - | 347 | 2.32 | 673 |
