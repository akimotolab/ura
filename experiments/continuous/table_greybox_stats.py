#!/usr/bin/env python3
"""
Generate LaTeX table for the linear coupling experiment (plot_vary_dy.py),
comparing URA-L-BFGS, URA-CMA-ES, L-BFGS, and CMA-ES across choices of A and d_y.

Wilcoxon tests on total FEs compare URA-L-BFGS against each of the other
three methods.

Usage:
    uv run python generate_latex_table_vary_dy.py [results_data_dir] [-o table.tex]
        [--total-hypotheses N]
"""

import argparse
from pathlib import Path

import numpy as np
from latex_stats import (
    check_upper_median_success,
    check_upper_success,
    format_entry,
    wilcoxon_compare,
)
from plot_vary_dy import (
    BUDGET_CAP_DEFAULT,
    DATA_DIR_DEFAULT,
    THRESHOLD_DEFAULT,
    build_method_style,
    build_plot_order,
    load_results,
)

# (display name, label in the result files)
METHODS = [
    ('URA-L-BFGS', 'URA-L-BFGS'),
    ('URA-CMA-ES', 'URA-CMA-ES'),
    ('L-BFGS', 'L-BFGS (white-box)'),
    ('CMA-ES', 'CMA-ES (black-box)'),
]

# Method display name -> display name it is tested against
COMPARISONS = {
    'URA-CMA-ES': 'URA-L-BFGS',
    'L-BFGS': 'URA-L-BFGS',
    'CMA-ES': 'URA-L-BFGS',
}

A_DESCRIPTIONS = {
    'qcoupling_cond1': '$1$',
    'qcoupling_cond1e4': '$10^4$',
}


def summarize(m_sub, threshold):
    """Median/IQR of |f-f^*| (clipped at threshold) and total FEs, plus raw total FEs by trial"""
    m_sub = m_sub.sort_values('trial')
    upper = np.maximum(m_sub['f_final'].to_numpy(), threshold)
    total_fe = m_sub['total_calls'].to_numpy(dtype=float)

    def med_iqr(x):
        q25, q50, q75 = np.percentile(x, [25, 50, 75])
        return q50, q75 - q25

    return {
        'upper_accuracy': dict(zip(('median', 'iqr'), med_iqr(upper))),
        'total_fe': dict(zip(('median', 'iqr'), med_iqr(total_fe))),
        'raw_fe_by_trial': dict(zip(m_sub['trial'], total_fe)),
    }


def paired_raw(ours, other):
    """Total FEs of the two methods, paired by trial index"""
    trials = sorted(set(ours['raw_fe_by_trial']) & set(other['raw_fe_by_trial']))
    return (np.array([ours['raw_fe_by_trial'][t] for t in trials]),
            np.array([other['raw_fe_by_trial'][t] for t in trials]))


def generate_table(df, plot_order, dy_values, threshold, total_hypotheses=None):
    """Generate LaTeX table for the given choices of A and d_y values"""
    names = [name for name, _ in METHODS]

    # Bonferroni correction over total_hypotheses tests
    if total_hypotheses is None:
        total_hypotheses = len(COMPARISONS) * len(plot_order) * len(dy_values)
    bonferroni_alpha = 0.05 / total_hypotheses

    lines = []
    lines.append("\\begin{tabular}{cccccccc}")
    lines.append("\\bottomrule")
    header = " & ".join(f"{n} \\ph" if n in COMPARISONS else n for n in names)
    lines.append(f"$\\kappa(\\boldsymbol{{A}})$ & $d_y$ & & {header} \\\\ \\hline")

    # Track success counts: strict (median=1e-6 AND iqr=0) and median (median=1e-6)
    strict_success = {n: 0 for n in names}
    median_success = {n: 0 for n in names}

    for prob_label in plot_order:
        desc = A_DESCRIPTIONS.get(prob_label, prob_label)
        n_rows = 2 * len(dy_values)

        for i, dim_y in enumerate(dy_values):
            sub = df[(df['prob_label'] == prob_label) & (df['dim_y'] == dim_y)]
            stats = {}
            for name, label in METHODS:
                m_sub = sub[sub['method'] == label]
                if m_sub.empty:
                    break
                stats[name] = summarize(m_sub, threshold)
            if len(stats) != len(METHODS):
                continue

            for name in names:
                acc = stats[name]['upper_accuracy']
                if check_upper_success(acc['median'], acc['iqr']):
                    strict_success[name] += 1
                if check_upper_median_success(acc['median']):
                    median_success[name] += 1

            # Wilcoxon tests only when both methods have perfect upper accuracy
            total_suffix = {name: '' for name in names}
            for other, ours in COMPARISONS.items():
                ours_acc = stats[ours]['upper_accuracy']
                other_acc = stats[other]['upper_accuracy']
                sign = ''
                if (check_upper_success(ours_acc['median'], ours_acc['iqr'])
                        and check_upper_success(other_acc['median'], other_acc['iqr'])):
                    sign = wilcoxon_compare(*paired_raw(stats[ours], stats[other]),
                                            alpha=bonferroni_alpha)
                # Add \ph if no sign, wrap signs in math mode
                total_suffix[other] = f" ${sign}$" if sign else " \\ph"

            upper_strs = []
            total_strs = []
            for name in names:
                acc = stats[name]['upper_accuracy']
                fe = stats[name]['total_fe']
                upper_suffix = " \\ph" if name in COMPARISONS else ""
                upper_strs.append(format_entry(acc['median'], acc['iqr'], is_upper_accuracy=True) + upper_suffix)
                total_strs.append(format_entry(fe['median'], fe['iqr']) + total_suffix[name])

            a_cell = f"\\multirowcell{{{n_rows}}}{{{desc}}}" if i == 0 else ""
            rule = "\\hline" if i == len(dy_values) - 1 else "\\cline{2-8}"
            lines.append(f"{a_cell} & \\multirowcell{{2}}{{{dim_y}}} &")
            lines.append(f"    $|f-f^*|$ & {' & '.join(upper_strs)} \\\\")
            lines.append(f"& & Total FEs & {' & '.join(total_strs)} \\\\ {rule}")

    # Add success row - bold the winner(s)
    # First by strict success count, then by median success count as tiebreaker
    best = max((strict_success[n], median_success[n]) for n in names)
    success_strs = []
    for name in names:
        s = f"{strict_success[name]} ({median_success[name]})"
        if (strict_success[name], median_success[name]) == best:
            s = f"\\textbf{{{s}}}"
        success_strs.append(f"{s} \\ph")

    lines.append(f"Total & & Successes & {' & '.join(success_strs)} \\\\ \\toprule")
    lines.append("\\end{tabular}")

    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(
        description='Generate LaTeX table for the linear coupling (vary d_y) experiment')
    parser.add_argument('results_dir', nargs='?', default=DATA_DIR_DEFAULT,
                        help=f'Path to linear-coupling results directory (default: {DATA_DIR_DEFAULT})')
    parser.add_argument('--threshold', type=float, default=THRESHOLD_DEFAULT,
                        help=f'Convergence threshold; |f-f^*| is clipped below at this value (default: {THRESHOLD_DEFAULT})')
    parser.add_argument('--output', '-o', help='Output file (default: print to stdout)')
    parser.add_argument('--total-hypotheses', type=int, default=None,
                        help='Total number of hypotheses for Bonferroni correction, e.g. to '
                             'include tests from other experiments (default: 3 × number of '
                             '(A, d_y) rows in this table)')

    args = parser.parse_args()

    plot_order = build_plot_order(zero_coupling=False)
    df = load_results(Path(args.results_dir), args.threshold, BUDGET_CAP_DEFAULT,
                      plot_order, build_method_style(ablation_compare=False))
    if df.empty:
        print("No results found.")
        return
    dy_values = sorted(df['dim_y'].unique())

    table = generate_table(df, plot_order, dy_values, args.threshold,
                           total_hypotheses=args.total_hypotheses)

    if args.output:
        with open(args.output, 'w') as f:
            f.write(table)
        print(f"Table written to {args.output}")
    else:
        print(table)


if __name__ == '__main__':
    main()
