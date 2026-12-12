# Layer 2 evaluation

Policy: `runs/layer2_run2_20261213-0143_s0/best/best_model.zip`  
10 episodes x 3 target motions (smooth, still, jumps) per mood, same seeds for every mood.

| Mood | Gaze err (deg) | Eye-target dist (m) | Eye height (m) | Head speed (rad/s) | Re-acquire (s) | Energy (J) | Jerk RMS |
|---|---|---|---|---|---|---|---|
| neutral (Layer 1) | 3.1 | 0.71 | 0.31 | 0.36 | 0.31 | 2.70 | 411 |
| curious | 5.0 | 0.65 | 0.31 | 0.56 | 0.57 | 3.08 | 481 |
| sleepy | 4.6 | 0.62 | 0.21 | 0.35 | 0.29 | 1.67 | 127 |
