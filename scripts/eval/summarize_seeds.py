"""Combine evaluate.py CSVs from several seeds into one table of mean +/- std.

    python scripts/eval/summarize_seeds.py results/seeds/*_eval.csv
Writes results/seeds/summary.md.
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from jerry import REPO_ROOT

METRICS = [("within_5deg_pct", "Within 5 deg (%)", 0), ("median_err_deg", "Median err (deg)", 1),
           ("reacquire_s", "Re-acquire (s)", 2), ("jerk_rms", "Jerk RMS", 0), ("energy_j", "Energy (J)", 2)]


def main(paths):
    data = defaultdict(lambda: defaultdict(list))
    for p in paths:
        with open(p) as f:
            for row in csv.DictReader(f):
                for key, *_ in METRICS:
                    data[(row["controller"], row["target"])][key].append(float(row[key]))
    lines = ["| Controller | Target | " + " | ".join(h for _, h, _ in METRICS) + " |", "|" + "---|" * (2 + len(METRICS))]
    for (ctl, tgt), vals in data.items():
        cells = []
        for key, _, dp in METRICS:
            v = np.array(vals[key])
            v = v[~np.isnan(v)]
            cells.append("-" if len(v) == 0 else f"{v.mean():.{dp}f} ± {v.std():.{dp}f}")
        lines.append(f"| {ctl} | {tgt} | " + " | ".join(cells) + " |")
    text = f"# Seed summary\n\n{len(paths)} seeds, mean ± std across seeds.\n\n" + "\n".join(lines) + "\n"
    out = REPO_ROOT / "results" / "seeds" / "summary.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(text)
    print(f"Wrote {out}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python scripts/eval/summarize_seeds.py results/seeds/*_eval.csv")
    main(sys.argv[1:])
