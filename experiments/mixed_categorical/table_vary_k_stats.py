#!/usr/bin/env python3
"""
Generate a LaTeX table for the vary-K experiment (the data behind plot_vary_k.py)
comparing URA (ours), CatCMA and ICatCMA.

Usage:
    uv run python generate_latex_table_vary_k.py <vary_k_output_dir> [-o table.tex]
        [--threshold 1e-6] [--budget-cap 1000000] [--alpha 128]

Conventions follow generate_latex_table_wra.py:
  * f_acc <= threshold + eps is set to the threshold (1e-6), i.e. "reached the target"
    == 1e-6, ignoring numerical error.
  * |F-F*| median is bold if it equals the threshold; the whole entry is bold if
    additionally the IQR is 0 (all seeds succeeded).
  * Wilcoxon signed-rank tests (URA vs. each other method) on Total FEs are only
    done when both methods succeeded on every seed; '>' means the other method
    needs significantly more FEs than URA, '<' significantly fewer, '=' no
    significant difference.  Bonferroni-corrected over all tests in the table
    (or --total-hypotheses, if folding in other experiments).
  * Failed runs count as --budget-cap FEs (as in plot_vary_k.py).
"""

import argparse

import numpy as np
from plot_vary_k import BUDGET_CAP_DEFAULT, THRESHOLD_DEFAULT, load_results
from scipy.stats import wilcoxon

EPS_DEFAULT = 1e-9

METHODS = [("asng", "URA (ours)"), ("catcma", "CatCMA"), ("icatcma", "ICatCMA")]

ANISOTROPIES = [
    ("identity", "Identity"),
    ("RE", r"Rotated\\$\kappa(\boldsymbol{A}) = 10^{2}$"),
    ("RE-illcond", r"Rotated\\$\kappa(\boldsymbol{A}) = 10^{6}$"),
]


def format_value(value):
    """Format a value in scientific notation (X.XXE±X)"""
    if value == 0:
        return "0.00E+0"
    exp = int(np.floor(np.log10(abs(value))))
    mantissa = value / (10**exp)
    if round(mantissa, 2) >= 10:  # guard against 9.999 -> 10.00
        mantissa /= 10
        exp += 1
    exp_str = f"+{exp}" if exp >= 0 else f"{exp}"
    return f"{mantissa:.2f}E{exp_str}"


def iqr(x):
    return float(np.quantile(x, 0.75) - np.quantile(x, 0.25))


def is_perfect(median, spread, threshold):
    return abs(median - threshold) < 1e-10 and abs(spread) < 1e-10


def format_entry(median, spread, bold_rule=None):
    """'median (iqr)'. bold_rule=threshold enables the 1e-6 bolding rule."""
    med_str, iqr_str = format_value(median), format_value(spread)
    if bold_rule is not None and abs(median - bold_rule) < 1e-10:
        if abs(spread) < 1e-10:
            return f"\\textbf{{{med_str} ({iqr_str})}}"
        return f"\\textbf{{{med_str}}} ({iqr_str})"
    return f"{med_str} ({iqr_str})"


def wilcoxon_compare(ours, other, alpha):
    """Return '<', '>', '=' or '' (test failed)."""
    try:
        _, p = wilcoxon(ours, other, alternative="two-sided")
    except ValueError:
        return ""
    if p > alpha:
        return "="
    if np.mean(other) > np.mean(ours):
        return ">"
    if np.mean(other) < np.mean(ours):
        return "<"
    return "="


def generate_table(df, threshold, budget_cap, alpha_choice=None, eps=EPS_DEFAULT, total_hypotheses=None):
    optimizers = [o for o, _ in METHODS if o in df["optimizer"].unique()]
    methods = [(o, n) for o, n in METHODS if o in optimizers]
    k_values = sorted(df["K"].unique())
    anisos = [(a, t) for a, t in ANISOTROPIES if a in df["anisotropy"].unique()]

    if total_hypotheses is None:
        total_hypotheses = (len(methods) - 1) * len(anisos) * len(k_values)
    n_tests = max(1, total_hypotheses)
    bonferroni_alpha = 0.05 / n_tests

    lines = [f"\\begin{{tabular}}{{{'c' * (3 + len(methods))}}}", "\\bottomrule"]
    header = " & ".join(f"{n}" + (" \\ph" if o != "asng" else "") for o, n in methods)
    lines.append(f"Choice of $\\boldsymbol{{A}}$ & $K$ & & {header} \\\\ \\hline")

    strict = {o: 0 for o in optimizers}
    median_ok = {o: 0 for o in optimizers}

    for ai, (aniso, aniso_title) in enumerate(anisos):
        for ki, K in enumerate(k_values):
            stats = {}
            for opt in optimizers:
                sub = df[(df["optimizer"] == opt) & (df["anisotropy"] == aniso) & (df["K"] == K)]
                if alpha_choice is None and not sub.empty:
                    sub = sub[sub["alpha"] == sorted(sub["alpha"].unique())[0]]
                elif alpha_choice is not None:
                    sub = sub[sub["alpha"] == alpha_choice]
                if sub.empty:
                    stats[opt] = None
                    continue
                sub = sub.sort_values("seed")
                raw_acc = sub["f_acc"].to_numpy()
                # Treat anything <= threshold + eps as exactly the threshold (ignore numerical error)
                acc = np.where(raw_acc <= threshold + eps, threshold, raw_acc)
                converged = acc <= threshold
                fe = np.where(converged, sub["f_eval"], budget_cap).astype(float)
                stats[opt] = dict(
                    seeds=sub["seed"].to_numpy(),
                    acc_med=float(np.median(acc)),
                    acc_iqr=iqr(acc),
                    fe=fe,
                    fe_med=float(np.median(fe)),
                    fe_iqr=iqr(fe),
                )
                s = stats[opt]
                s["perfect"] = is_perfect(s["acc_med"], s["acc_iqr"], threshold)
                if s["perfect"]:
                    strict[opt] += 1
                if abs(s["acc_med"] - threshold) < 1e-10:
                    median_ok[opt] += 1

            acc_cells, fe_cells = [], []
            ours = stats.get("asng")
            for opt, _ in methods:
                s = stats[opt]
                if s is None:
                    acc_cells.append("--" + (" \\ph" if opt != "asng" else ""))
                    fe_cells.append("--" + (" \\ph" if opt != "asng" else ""))
                    continue
                acc_str = format_entry(s["acc_med"], s["acc_iqr"], bold_rule=threshold)
                fe_str = format_entry(s["fe_med"], s["fe_iqr"])
                if opt == "asng":
                    acc_cells.append(acc_str)
                    fe_cells.append(fe_str)
                    continue
                sign = ""
                if ours is not None and ours["perfect"] and s["perfect"]:
                    common, i_o, i_s = np.intersect1d(
                        ours["seeds"], s["seeds"], return_indices=True
                    )
                    sign = wilcoxon_compare(ours["fe"][i_o], s["fe"][i_s], bonferroni_alpha)
                acc_cells.append(f"{acc_str} \\ph")
                fe_cells.append(f"{fe_str} ${sign}$" if sign else f"{fe_str} \\ph")

            a_cell = (
                f"\\multirowcell{{{2 * len(k_values)}}}{{{aniso_title}}}" if ki == 0 else ""
            )
            end = " \\\\ \\hline" if ki == len(k_values) - 1 else " \\\\ \\cline{2-" + str(3 + len(methods)) + "}"
            lines.append(f"{a_cell} & \\multirowcell{{2}}{{{K}}} & $|f-f^*|$ & {' & '.join(acc_cells)} \\\\")
            lines.append(f"& & Total FEs & {' & '.join(fe_cells)}{end}")

    # Success row: winners (by strict count, then median count) in bold
    keys = {o: (strict[o], median_ok[o]) for o in optimizers}
    best = max(keys.values())
    cells = []
    for opt, _ in methods:
        c = f"{strict[opt]} ({median_ok[opt]})"
        if keys[opt] == best:
            c = f"\\textbf{{{c}}}"
        cells.append(c + " \\ph")
    lines.append(f"Total & & Successes & {' & '.join(cells)} \\\\ \\toprule")
    lines.append("\\end{tabular}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Generate LaTeX table for vary-K results")
    parser.add_argument("results_dir", help="Path to vary_k output directory")
    parser.add_argument("--threshold", type=float, default=THRESHOLD_DEFAULT)
    parser.add_argument("--budget-cap", type=float, default=BUDGET_CAP_DEFAULT)
    parser.add_argument(
        "--alpha", type=int, default=None, help="alpha to tabulate (default: smallest found)"
    )
    parser.add_argument(
        "--eps",
        type=float,
        default=EPS_DEFAULT,
        help="f_acc <= threshold + eps is treated as exactly the threshold (default: 1e-9)",
    )
    parser.add_argument(
        "--total-hypotheses",
        type=int,
        default=None,
        help="Total number of hypotheses for Bonferroni correction "
        "(default: number of URA-vs-other comparisons in this table)",
    )
    parser.add_argument("--output", "-o", help="Output file (default: stdout)")
    args = parser.parse_args()

    from pathlib import Path

    df = load_results(Path(args.results_dir), args.threshold, args.budget_cap)
    if df.empty:
        print("No results found.")
        return

    table = generate_table(df, args.threshold, args.budget_cap, args.alpha, args.eps, args.total_hypotheses
    )
    if args.output:
        with open(args.output, "w") as f:
            f.write(table)
        print(f"Table written to {args.output}")
    else:
        print(table)


if __name__ == "__main__":
    main()
