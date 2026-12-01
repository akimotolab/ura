"""Collect the per-run *_final.csv files written by run_single.py into the
summary.json format of run_experiment.py.

Usage:
    uv run python collect_summary.py RUN_DIR [--dim 20]

RUN_DIR holds one sub-directory per configuration (standard, ablate_es, ...);
writes RUN_DIR/summary.json.
"""

import argparse
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np


def iqr(v):
    q1, q3 = np.percentile(v, [25, 75])
    return float(q3 - q1)


def entry(raw, clamp=False):
    v = np.maximum(np.asarray(raw, float), 1e-6) if clamp else np.asarray(raw, float)
    return {"median": float(np.median(v)), "iqr": iqr(v), "raw": list(map(float, raw))}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dir")
    ap.add_argument("--dim", type=int, default=20)
    args = ap.parse_args()
    d = args.dim
    runs = defaultdict(lambda: defaultdict(dict))
    for f in glob.glob(os.path.join(args.run_dir, "*", f"*_{d}_{d}_*_final.csv")):
        config = os.path.basename(os.path.dirname(f))
        m = re.search(rf"(SMD\d+|WRA\d+)_{d}_{d}_(\d+)_final\.csv$", f)
        with open(f) as fh:
            vals = dict(line.strip().split(",") for line in fh if line.strip())
        runs[config][m[1]][int(m[2])] = {k: float(v) for k, v in vals.items()}
    summary = {}
    for config, probs in runs.items():
        summary[config] = {}
        for p, by_run in probs.items():
            r = [by_run[k] for k in sorted(by_run)]
            up = [x["f_upper_calls"] for x in r]
            lo = [x["f_lower_calls"] for x in r]
            summary[config][p] = {
                "upper_accuracy": entry([x["f_upper_acc"] for x in r], clamp=True),
                "lower_accuracy": entry([x["f_lower_acc"] for x in r]),
                "upper_fe": entry(up),
                "lower_fe": entry(lo),
                "total_fe": entry([u + w for u, w in zip(up, lo)]),
            }
    out = os.path.join(args.run_dir, "summary.json")
    with open(out, "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"wrote {out}: " + ", ".join(f"{c} ({len(p)} problems)" for c, p in summary.items()))


if __name__ == "__main__":
    main()
