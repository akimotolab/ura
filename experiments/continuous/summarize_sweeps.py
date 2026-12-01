"""Tables for the URA-CMA-ES sweeps on SMD1/2/5/7 (20 runs each):

  dims   scaling in d_x and d_y (paper: Table "dims"); median FEs over successful runs
  tau    early-stopping threshold tau_threshold (supplement: Table "tau")
  sens   n_omega, c_max and the lower-level iteration cap (supplement: Table "sens")

Usage:
    uv run python summarize_sweeps.py {dims,tau,sens} SWEEP_DIR DEFAULT_DIR [--csv runs.csv]

SWEEP_DIR is the output root of the sweep jobs (run_single.py --out), and
DEFAULT_DIR the output root of the d=20 standard runs, whose
standard/SMD{1,2,5,7}_20_20_* results are reused for the default setting.
"""

import argparse
import glob
import os
import re

import numpy as np
import pandas as pd

PROBLEMS = re.compile(r"(SMD[1257])_(\d+)_(\d+)_(\d+)_final\.csv$")


def read(f):
    with open(f) as fh:
        d = {k: float(v) for k, v in (line.strip().split(",") for line in fh if line.strip())}
    m = PROBLEMS.search(f)
    return dict(problem=m[1], dx=int(m[2]), dy=int(m[3]), run=int(m[4]),
                ok=d["f_upper_acc"] <= 1e-6, ufe=d["f_upper_calls"], lfe=d["f_lower_calls"],
                lacc=d.get("f_lower_acc", np.nan))


def files(root, sub):
    return [f for f in glob.glob(os.path.join(root, sub, "SMD*_final.csv")) if PROBLEMS.search(f)]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("kind", choices=["dims", "tau", "sens"])
    ap.add_argument("sweep_dir")
    ap.add_argument("default_dir")
    ap.add_argument("--csv", default=None)
    a = ap.parse_args()
    default = [dict(read(f), setting="default") for f in files(a.default_dir, "standard")
               if "_20_20_" in f]
    pd.set_option("display.width", 200)
    fmt = lambda v: f"{v:.2e}"  # noqa: E731

    if a.kind == "dims":
        R = pd.DataFrame(default + [dict(read(f), setting="default")
                                    for f in files(a.sweep_dir, "standard")])

        def agg(g):
            s = g[g.ok]
            return pd.Series(dict(succ=f"{g.ok.sum()}/{len(g)}",
                                  ufe=np.median(s.ufe) if len(s) else np.nan,
                                  lfe=np.median(s.lfe) if len(s) else np.nan))
        T = R.groupby(["problem", "dx", "dy"]).apply(agg, include_groups=False)
    else:
        rows = list(default)
        for f in glob.glob(os.path.join(a.sweep_dir, "standard+*", "SMD*_final.csv")):
            setting = os.path.basename(os.path.dirname(f)).replace("standard+", "")
            is_tau = setting.startswith("tau")
            if (a.kind == "tau") == is_tau and PROBLEMS.search(f):
                rows.append(dict(read(f), setting=setting))
        R = pd.DataFrame(rows)
        R = R[(R.dx == 20) & (R.dy == 20)]

        def agg(g):
            return pd.Series(dict(succ=f"{g.ok.sum()}/{len(g)}", ufe=np.median(g.ufe),
                                  lfe=np.median(g.lfe), lacc=np.median(g.lacc)))
        T = R.groupby(["setting", "problem"]).apply(agg, include_groups=False)
    if a.csv:
        R.to_csv(a.csv, index=False)
    print(T.to_string(float_format=fmt))


if __name__ == "__main__":
    main()
