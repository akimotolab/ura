"""ECDF of runs reaching |F - F*| <= 1e-6 against total FEs on SMD1-8 and WRA1-11
(paper: Fig. "ecdf").

Every method stops on reaching the target, so a successful run's total FE count
is its FE count to target.

Usage:
    uv run python plot_ecdf_smd_wra.py URA_SUMMARY.json [--baseline NAME=SUMMARY.json ...]
        [--out plot_ecdf_smd_wra.pdf]

URA_SUMMARY.json is the summary.json of run_experiment.py (its "standard"
entry is used). Baselines (e.g. BL-CMA-ES, BOC) are not distributed with this
code; pass their per-run summaries in the same format to add their curves.
"""

import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scienceplots  # noqa: F401

PROBLEMS = {"SMD": [f"SMD{i}" for i in range(1, 9)], "WRA": [f"WRA{i}" for i in range(1, 12)]}


def hits(name, summary):
    rows = []
    for suite, problems in PROBLEMS.items():
        for p in problems:
            v = summary.get(p, summary.get(p.lower()))
            if v is None:
                continue
            for r, (acc, fe) in enumerate(zip(v["upper_accuracy"]["raw"], v["total_fe"]["raw"])):
                rows.append((name, suite, p, r, fe if acc <= 1e-6 else np.inf))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("ura_summary")
    ap.add_argument("--baseline", action="append", default=[], metavar="NAME=PATH")
    ap.add_argument("--out", default="plot_ecdf_smd_wra.pdf")
    args = ap.parse_args()

    with open(args.ura_summary) as f:
        sources = {"URA-CMA-ES": json.load(f)["standard"]}
    for spec in args.baseline:
        name, path = spec.split("=", 1)
        with open(path) as f:
            sources[name] = json.load(f)
    rows = [r for name, s in sources.items() for r in hits(name, s)]
    H = pd.DataFrame(rows, columns=["method", "suite", "problem", "run", "fe_to_target"])

    with plt.style.context(["science", "bright", "grid"]):
        fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.3), sharey=True)
        grid = np.logspace(5, 7, 400)
        for ax, suite in zip(axs, PROBLEMS):
            for m in sources:
                h = H[(H.suite == suite) & (H.method == m)].fe_to_target.to_numpy()
                ax.step(grid, [(h <= b).mean() for b in grid], where="post", label=m)
            ax.set_xscale("log")
            ax.set_xlim(1e5, 1e7)
            ax.set_ylim(0, 1.02)
            ax.set_xlabel("total FEs (upper + lower)")
            ax.set_title(f"{suite} suite ({len(PROBLEMS[suite])} problems $\\times$ 20 runs)")
        axs[0].set_ylabel(r"fraction of runs with $|F-F^*|\leq 10^{-6}$")
        axs[0].legend(loc="upper left", fontsize=7)
        fig.tight_layout()
        fig.savefig(args.out)
        plt.close(fig)
    print(H.groupby(["suite", "method"]).fe_to_target.apply(
        lambda s: f"{np.isfinite(s).sum()}/{len(s)}"))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
