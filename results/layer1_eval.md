# Layer 1 evaluation

5 episodes per target mode, seeds 0-4, 10 s each.

| Controller | Target | Mean err (deg) | Median err (deg) | Within 5 deg (%) | Re-acquire (s) | Jerk RMS (rad/s^3) | Energy (J) | Return |
|---|---|---|---|---|---|---|---|---|
| scripted baseline | smooth | 2.3 | 1.1 | 95 | - | 77 | 0.25 | 480 |
| scripted baseline | still | 1.2 | 0.0 | 96 | - | 81 | 0.24 | 486 |
| scripted baseline | jumps | 7.3 | 1.5 | 73 | 0.77 | 220 | 1.03 | 414 |
| scripted baseline | drift | 6.1 | 5.3 | 42 | - | 81 | 0.37 | 421 |
