# Layer 1 evaluation

Policy: `runs/layer1_run2_20261212-0112_s0/best/best_model.zip`  
10 episodes per target mode, seeds 0-9, 10 s each.

| Controller | Target | Mean err (deg) | Median err (deg) | Within 5 deg (%) | Re-acquire (s) | Jerk RMS (rad/s^3) | Energy (J) | Return |
|---|---|---|---|---|---|---|---|---|
| scripted baseline | smooth | 5.0 | 2.9 | 88 | - | 91 | 0.57 | 449 |
| scripted baseline | still | 3.2 | 2.2 | 87 | - | 66 | 0.18 | 440 |
| scripted baseline | jumps | 10.2 | 3.0 | 67 | 0.66 | 247 | 1.37 | 367 |
| scripted baseline | drift | 7.9 | 7.3 | 38 | - | 66 | 0.35 | 372 |
| RL policy | smooth | 96.8 | 97.0 | 0 | - | 634 | 3.53 | -105 |
| RL policy | still | 96.3 | 97.4 | 0 | - | 624 | 3.50 | -103 |
| RL policy | jumps | 102.6 | 108.5 | 0 | - | 633 | 3.72 | -113 |
| RL policy | drift | 100.0 | 101.0 | 0 | - | 624 | 3.50 | -110 |
