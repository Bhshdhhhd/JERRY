# Layer 2 evaluation

Policy: `runs/layer2_run1_20261213-0103_s0/best/best_model.zip`  
10 episodes x 3 target motions (smooth, still, jumps) per mood, same seeds for every mood.

| Mood | Gaze err (deg) | Eye-target dist (m) | Eye height (m) | Head speed (rad/s) | Re-acquire (s) | Energy (J) | Jerk RMS |
|---|---|---|---|---|---|---|---|
| neutral (Layer 1) | 3.1 | 0.71 | 0.31 | 0.36 | 0.31 | 2.70 | 411 |
| curious | 4.9 | 0.52 | 0.37 | 3.57 | 0.35 | 16.93 | 769 |
| sleepy | 4.5 | 0.61 | 0.20 | 0.34 | 0.41 | 1.22 | 132 |
