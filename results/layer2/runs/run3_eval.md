# Layer 2 evaluation

Policy: `runs/layer2_run3_20261213-0219_s0/best/best_model.zip`  
10 episodes x 3 target motions (smooth, still, jumps) per mood, same seeds for every mood.

| Mood | Gaze err (deg) | Eye-target dist (m) | Eye height (m) | Head speed (rad/s) | Re-acquire (s) | Energy (J) | Jerk RMS |
|---|---|---|---|---|---|---|---|
| neutral (Layer 1) | 3.1 | 0.71 | 0.31 | 0.36 | 0.31 | 2.70 | 411 |
| curious | 5.3 | 0.46 | 0.40 | 0.57 | 0.57 | 2.83 | 509 |
| sleepy | 4.2 | 0.60 | 0.23 | 0.37 | 0.36 | 1.05 | 122 |
