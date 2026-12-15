"""Layer 1 evaluation metrics, computed from one episode's log."""
from __future__ import annotations

import numpy as np


def episode_metrics(err_deg, qpos, energy_j, jump_times, dt: float) -> dict:
    """err_deg: gaze error per step; qpos: (T, 5) joint angles; energy_j: per-step energy;
    jump_times: step indices where the target jumped."""
    err = np.asarray(err_deg)
    q = np.asarray(qpos)
    jerk = np.diff(q, n=3, axis=0) / dt ** 3 if len(q) > 3 else np.zeros((1, q.shape[1]))
    reacquire = []
    for j in jump_times:                       # time until error < 5 deg and stays for 0.2 s
        hold = int(round(0.2 / dt))
        after = err[j:]
        ok = np.where(np.convolve(after < 5, np.ones(hold), "valid") == hold)[0]
        reacquire.append(ok[0] * dt if len(ok) else np.nan)
    return {
        "mean_err_deg": float(err.mean()),
        "median_err_deg": float(np.median(err)),
        "within_5deg_pct": float(100 * (err < 5).mean()),
        "reacquire_s": float(np.nanmean(reacquire)) if reacquire else np.nan,
        "jerk_rms": float(np.sqrt((jerk ** 2).mean())),
        "energy_j": float(np.sum(energy_j)),
    }
