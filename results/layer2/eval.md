# Layer 2 evaluation

Policy: `models/layer2_moods/model.zip (training run layer2_run4)`  
10 episodes x 3 target motions (smooth, still, jumps) per mood, same seeds for every mood.

| Mood | Gaze err (deg) | Eye-target dist (m) | Eye height (m) | Head speed (rad/s) | Re-acquire (s) | Energy (J) | Jerk RMS |
|---|---|---|---|---|---|---|---|
| neutral (Layer 1) | 3.1 | 0.71 | 0.31 | 0.36 | 0.31 | 2.70 | 411 |
| awake | 3.7 | 0.54 | 0.37 | 0.42 | 0.25 | 1.89 | 302 |
| curious | 4.3 | 0.47 | 0.38 | 0.41 | 0.36 | 2.53 | 303 |
| sleepy | 5.1 | 0.61 | 0.21 | 0.33 | 0.43 | 1.17 | 53 |
