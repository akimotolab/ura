"""Success rate and total FEs of the URA-CMA-ES ablations on SMD1-8 and WRA1-11
(paper: Fig. "ablation_smd_wra").

Reads the summary.json written by

    uv run python run_experiment.py --configs standard,ablate_es,ablate_ws_a,ablate_ws_b \
        --output-dir OUT

Usage:
    uv run python plot_ablation_smd_wra.py OUT/summary.json [--out ablation_smd_wra.pdf]

A run succeeds if |F - F*| <= 1e-6. Total FEs are medians and IQRs over all
runs, with failed runs counted at the FE budget; hollow markers mark a success
rate below 100%.
"""

import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
import scienceplots  # noqa: F401

plt.style.use(["science", "grid", "bright"])

THRESHOLD = 1e-6
FE_BUDGET = 1e7
GROUPS = [("SMD", [f"SMD{i}" for i in range(1, 9)]), ("WRA", [f"WRA{i}" for i in range(1, 12)])]
CONDITIONS = [
    ("standard", "Full", "C0", "o"),
    ("ablate_es", "No early stopping", "C1", "s"),
    ("ablate_ws_a", "(a)", "C2", "^"),
    ("ablate_ws_b", "(b)", "C3", "v"),
]


def stats(entry):
    acc = np.asarray(entry["upper_accuracy"]["raw"], float)
    fes = np.asarray(entry["total_fe"]["raw"], float)
    ok = acc <= THRESHOLD
    fes = np.where(ok, np.minimum(fes, FE_BUDGET), FE_BUDGET)
    q1, med, q3 = np.percentile(fes, [25, 50, 75])
    return ok.mean(), med, med - q1, q3 - med


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("summary")
    ap.add_argument("--out", default="ablation_smd_wra.pdf")
    args = ap.parse_args()
    with open(args.summary) as f:
        summary = json.load(f)

    fig, axes = plt.subplots(2, 2, figsize=(3.5, 3.0), sharey="row",
                             gridspec_kw={"width_ratios": [8, 11]})
    offsets = np.linspace(-0.15, 0.15, len(CONDITIONS))
    for col, (name, problems) in enumerate(GROUPS):
        ax_rate, ax_fe = axes[0, col], axes[1, col]
        x = np.arange(1, len(problems) + 1)
        for (cond, label, color, marker), dx in zip(CONDITIONS, offsets):
            if cond not in summary:
                continue
            idx = [i for i, p in enumerate(problems) if p in summary[cond]]
            if not idx:
                continue
            rows = [stats(summary[cond][problems[i]]) for i in idx]
            rate, med, lo, hi = map(np.array, zip(*rows))
            xs = x[idx]
            face = [color if r == 1 else "none" for r in rate]
            ax_rate.scatter(xs + dx, rate, marker=marker, edgecolors=color, facecolors=face,
                            label=label, zorder=3)
            ax_fe.errorbar(xs + dx, med, yerr=[lo, hi], fmt="none", ecolor=color, capsize=2)
            ax_fe.scatter(xs + dx, med, marker=marker, edgecolors=color, facecolors=face,
                          zorder=3)
        ax_rate.set_title(name)
        ax_fe.set_yscale("log")
        for ax in (ax_rate, ax_fe):
            ax.set_xticks(x)
            ax.xaxis.set_minor_locator(plt.NullLocator())
        ax_fe.set_xlabel(f"{name} problem")
    axes[0, 0].set_ylabel("Success rate")
    axes[1, 0].set_ylabel("Total FEs")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=True,
               bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    fig.savefig(args.out, bbox_inches="tight")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
