#!/usr/bin/env python3
"""
Generate a LaTeX table for the vary-alpha experiment (the data behind
plot_vary_k_alpha_compare.py; identity, K=5) comparing URA (ours) and CatCMA
for a in {0, 1, 2, 4, ..., 128}.

Usage:
    uv run python generate_latex_table_alpha_compare.py <vary_alpha_output_dir> [-o table.tex]
        [--threshold 1e-6] [--budget-cap 1000000]

Conventions follow generate_latex_table_vary_k.py.
"""

import argparse
from pathlib import Path

import numpy as np
from plot_vary_k_alpha_compare import (
    ALPHA_ORDER,
    BUDGET_CAP_DEFAULT,
    THRESHOLD_DEFAULT,
    load_results,
)
from table_vary_k_stats import (
    EPS_DEFAULT,
    format_entry,
    iqr,
    is_perfect,
    wilcoxon_compare,
)

METHODS = [("asng", "URA (ours)"), ("catcma", "CatCMA")]


def generate_table(df, threshold, budget_cap, eps=EPS_DEFAULT, total_hypotheses=None):
    optimizers = [o for o, _ in METHODS if o in df["optimizer"].unique()]
    methods = [(o, n) for o, n in METHODS if o in optimizers]
    alphas = [a for a in ALPHA_ORDER if a in df["alpha"].unique()]

    if total_hypotheses is None:
        total_hypotheses = (len(methods) - 1) * len(alphas)
    bonferroni_alpha = 0.05 / max(1, total_hypotheses)

    lines = [f"\\begin{{tabular}}{{{'c' * (2 + len(methods))}}}", "\\bottomrule"]
    header = " & ".join(f"{n}" + (" \\ph" if o != "asng" else "") for o, n in methods)
    lines.append(f"$a$ & & {header} \\\\ \\hline")

    strict = {o: 0 for o in optimizers}
    median_ok = {o: 0 for o in optimizers}

    for ai, a in enumerate(alphas):
        stats = {}
        for opt in optimizers:
            sub = df[(df["optimizer"] == opt) & (df["alpha"] == a)]
            if sub.empty:
                stats[opt] = None
                continue
            sub = sub.sort_values("seed")
            raw_acc = sub["f_acc"].to_numpy()
            acc = np.where(raw_acc <= threshold + eps, threshold, raw_acc)
            converged = acc <= threshold
            fe = np.where(converged, sub["f_eval"], budget_cap).astype(float)
            s = dict(
                seeds=sub["seed"].to_numpy(),
                acc_med=float(np.median(acc)),
                acc_iqr=iqr(acc),
                fe=fe,
                fe_med=float(np.median(fe)),
                fe_iqr=iqr(fe),
            )
            s["perfect"] = is_perfect(s["acc_med"], s["acc_iqr"], threshold)
            strict[opt] += s["perfect"]
            median_ok[opt] += abs(s["acc_med"] - threshold) < 1e-10
            stats[opt] = s

        acc_cells, fe_cells = [], []
        ours = stats.get("asng")
        for opt, _ in methods:
            s = stats[opt]
            ph = " \\ph" if opt != "asng" else ""
            if s is None:
                acc_cells.append("--" + ph)
                fe_cells.append("--" + ph)
                continue
            acc_str = format_entry(s["acc_med"], s["acc_iqr"], bold_rule=threshold)
            fe_str = format_entry(s["fe_med"], s["fe_iqr"])
            if opt == "asng":
                acc_cells.append(acc_str)
                fe_cells.append(fe_str)
                continue
            sign = ""
            if ours is not None and ours["perfect"] and s["perfect"]:
                _, i_o, i_s = np.intersect1d(ours["seeds"], s["seeds"], return_indices=True)
                sign = wilcoxon_compare(ours["fe"][i_o], s["fe"][i_s], bonferroni_alpha)
            acc_cells.append(f"{acc_str} \\ph")
            fe_cells.append(f"{fe_str} ${sign}$" if sign else f"{fe_str} \\ph")

        end = " \\\\ \\hline" if ai == len(alphas) - 1 else " \\\\ \\cline{1-" + str(2 + len(methods)) + "}"
        lines.append(f"\\multirowcell{{2}}{{{a}}} & $|f-f^*|$ & {' & '.join(acc_cells)} \\\\")
        lines.append(f"& Total FEs & {' & '.join(fe_cells)}{end}")

    keys = {o: (strict[o], median_ok[o]) for o in optimizers}
    best = max(keys.values())
    cells = []
    for opt, _ in methods:
        c = f"{strict[opt]} ({median_ok[opt]})"
        if keys[opt] == best:
            c = f"\\textbf{{{c}}}"
        cells.append(c + (" \\ph" if opt != "asng" else ""))
    lines.append(f"Total & Successes & {' & '.join(cells)} \\\\ \\toprule")
    lines.append("\\end{tabular}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Generate LaTeX table for vary-alpha results")
    parser.add_argument("results_dir", help="Path to vary_alpha output directory")
    parser.add_argument("--threshold", type=float, default=THRESHOLD_DEFAULT)
    parser.add_argument("--budget-cap", type=float, default=BUDGET_CAP_DEFAULT)
    parser.add_argument("--eps", type=float, default=EPS_DEFAULT)
    parser.add_argument(
        "--total-hypotheses",
        type=int,
        default=None,
        help="Total number of hypotheses for Bonferroni correction "
        "(default: number of URA-vs-CatCMA comparisons in this table)",
    )
    parser.add_argument("--output", "-o", help="Output file (default: stdout)")
    args = parser.parse_args()

    df = load_results(Path(args.results_dir), args.threshold, args.budget_cap)
    if df.empty:
        print("No results found.")
        return

    table = generate_table(df, args.threshold, args.budget_cap, args.eps, args.total_hypotheses)
    if args.output:
        with open(args.output, "w") as f:
            f.write(table)
        print(f"Table written to {args.output}")
    else:
        print(table)


if __name__ == "__main__":
    main()
