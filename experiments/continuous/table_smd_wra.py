"""URA-CMA-ES columns of the SMD and WRA result tables (paper: Tables "smd" and
"wra"): |F - F*|, upper/lower/total FEs (medians and IQRs), successes, the
lower-level optimality gap at the returned solution, and the ratio of lower- to
upper-level FEs.

Usage:
    uv run python table_smd_wra.py RUN_DIR [--config standard] [--dim 20] [--csv out.csv]

RUN_DIR is the --output-dir of run_experiment.py; it holds summary.json and
<config>/<problem>_<d>_<d>_<run>_best.csv. The gap is f(x, y) - f(x, y*(x))
for SMD and f(x, y_worst(x)) - f(x, y) for WRA, computed against the exact
optimal response of the returned upper-level solution x. IQRs use the same
interpolation as the paper (positions (i - 0.5)/n).
"""

import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd

from ura.benchmarks import minmax as ff
from ura.benchmarks.minmax import WRA_FUNCTION_NAMES
from ura.benchmarks.smd import SMD_PROBLEMS
from ura.fidelity_oracles import smd_y_star

ORDER = [f"SMD{i}" for i in range(1, 9)] + [f"WRA{i}" for i in range(1, 12)]


def gap_fn(prob, d):
    if prob in WRA_FUNCTION_NAMES:
        B = ff.setB(d, d, 1).setB()
        yb = np.array([[-3.0] * d, [3.0] * d])
        f = getattr(ff.minmaxf(B, yb[:, 0], yb[:, 0]), WRA_FUNCTION_NAMES[prob])
        worst = ff.call_worst(int(prob[3:]), yb[:, 0], d, B)
        return lambda x, y: float(f(x, worst.yworst(x)) - f(x, y))
    p = {c.__name__: c for c in SMD_PROBLEMS}[prob](d, d)
    return lambda x, y: float(p.f_lower(x, y) - p.f_lower(x, smd_y_star(p, x)))


def quart(v):
    """Median and IQR with MATLAB-style interpolation (positions (i - 0.5)/n)."""
    v = np.sort(np.asarray(v, float))
    pos = (np.arange(1, len(v) + 1) - 0.5) / len(v)
    q1, q3 = np.interp([0.25, 0.75], pos, v)
    return float(np.median(v)), float(q3 - q1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dir")
    ap.add_argument("--config", default="standard")
    ap.add_argument("--dim", type=int, default=20)
    ap.add_argument("--csv", default=None, help="also write per-run rows here")
    args = ap.parse_args()
    d = args.dim

    with open(os.path.join(args.run_dir, "summary.json")) as f:
        summary = json.load(f)[args.config]

    rows = []
    for fn in glob.glob(os.path.join(args.run_dir, args.config, f"*_{d}_{d}_*_best.csv")):
        m = re.search(rf"/(SMD\d+|WRA\d+)_{d}_{d}_(\d+)_best", fn)
        v = np.loadtxt(fn, delimiter=",").ravel()
        x, y = v[2:2 + d], v[2 + d:2 + 2 * d]
        rows.append(dict(problem=m.group(1), run=int(m.group(2)), gap=gap_fn(m.group(1), d)(x, y)))
    gaps = pd.DataFrame(rows)
    if args.csv:
        gaps.to_csv(args.csv, index=False)

    out = []
    for p in ORDER:
        if p not in summary:
            continue
        s = summary[p]
        acc = np.asarray(s["upper_accuracy"]["raw"], float)
        up = np.asarray(s["upper_fe"]["raw"], float)
        lo = np.asarray(s["lower_fe"]["raw"], float)
        row = {"problem": p, "successes": int((acc <= 1e-6).sum()), "runs": len(acc)}
        for name, val in [("|F-F*|", np.maximum(acc, 1e-6)), ("upper FEs", up),
                          ("lower FEs", lo), ("total FEs", up + lo), ("lower/upper", lo / up)]:
            row[name], row[name + " IQR"] = quart(val)
        g = gaps.loc[gaps.problem == p, "gap"]
        if len(g):
            row["gap"], row["gap IQR"] = quart(g)
        out.append(row)
    pd.set_option("display.width", 250)
    print(pd.DataFrame(out).to_string(index=False, float_format=lambda v: f"{v:.2E}"))


if __name__ == "__main__":
    main()
