"""Convergence plot for the AR-coating comparison (paper figure).

Median and IQR over seeds of the best-so-far gap f_best - f* versus objective
evaluations (gradient calls excluded), one line per method.  Runs that reach
the target stop there; their gap is held at the tolerance afterwards.

    uv run --group dev python plot_ar_coating.py RUNS_DIR --out plot_ar_coating.pdf
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scienceplots  # noqa: F401

LABELS = {
    "asng-lbfgs": "URA-ASNG-L-BFGS",
    "asng-lbfgs-noes": "URA-ASNG-L-BFGS (no ES)",
    "asng-cma": "URA-ASNG-CMA",
    "asng-cma-noes": "URA-ASNG-CMA (no ES)",
    "icatcma": "ICatCMA",
    "catcma": "CatCMA",
}

ap = argparse.ArgumentParser()
ap.add_argument("root", type=Path)
ap.add_argument("--out", type=Path, default=Path("plot_ar_coating.pdf"))
ap.add_argument("--tol", type=float, default=1e-6)
ap.add_argument("--budget", type=float, default=1e6)
a = ap.parse_args()

plt.style.use(["science", "grid", "bright"])
fig, ax = plt.subplots(figsize=(3.5, 2.4))
grid = np.logspace(3, np.log10(a.budget), 200)
for m, label in LABELS.items():
    finals = sorted((a.root / m).glob("seed_*_final.csv"))
    if not finals:
        continue
    curves = []
    for f in finals:
        target = pd.read_csv(f)["target"][0]
        tr = pd.read_csv(f.with_name(f.name.replace("_final", "_trace")))
        gap = np.maximum(tr["best"].to_numpy() - target, a.tol)
        idx = np.searchsorted(tr["f_eval"].to_numpy(), grid, side="right") - 1
        curves.append(np.where(idx >= 0, gap[np.clip(idx, 0, None)], np.nan))
    C = np.array(curves)
    med = np.nanmedian(C, axis=0)
    lo, hi = np.nanpercentile(C, 25, axis=0), np.nanpercentile(C, 75, axis=0)
    ls = "--" if m.endswith("noes") else "-"
    (line,) = ax.plot(grid, med, ls, label=label, lw=1)
    ax.fill_between(grid, lo, hi, color=line.get_color(), alpha=0.15, lw=0)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("Function evaluations")
ax.set_ylabel(r"$f_{\mathrm{best}} - f^*$ (\%)")
ax.set_ylim(a.tol / 2, 10)
ax.legend(fontsize=5.5, loc="lower left", frameon=True)
fig.savefig(a.out, bbox_inches="tight")
print("saved", a.out)
