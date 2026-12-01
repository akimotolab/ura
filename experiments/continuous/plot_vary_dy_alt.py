"""Plot success rate and total function evaluations vs the inner condition
number kappa(A) for URA-L-BFGS against the alternating CMA-ES / L-BFGS
baseline (run_linear_coupling.py's "Alt-CMA-LBFGS (N=...)" methods) on the
coupled linear benchmark.

One column per d_y (10, 100, 1000): success rate on top, total FEs (upper +
lower calls) to reach f_upper_min <= threshold at the bottom, kappa(A) on a
log x-axis. Styling, data loading and conventions follow plot_vary_dy.py
(whose loader this reuses): open markers where not all seeds converged, with
failed runs counted at the budget cap; dotted line = gradient calls.
URA-L-BFGS keeps its C0 circle, and the Alt variants take the markers/colors
plot_vary_dy.py gives its other three methods. N=1000 is left out.

Usage:
    uv run python plot_vary_dy_alt.py [results_data_dir] [--threshold 1e-6]
        [--out plot_vary_dy_alt.pdf] [--budget-cap 1000000]
        [--cond-exps 0,1,2,3,4] [--dim-ys 10,100,1000]
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from plot_vary_dy import (
    BUDGET_CAP_DEFAULT,
    DATA_DIR_DEFAULT,
    THRESHOLD_DEFAULT,
    load_results,
    safe_name,
)
from run_linear_coupling import ALT_LABELS, COND_EXPS, DIM_Y_LIST, cond_label

ALT_N_PLOTTED = [1, 10, 100]
DIM_YS_DEFAULT = [10, 100, 1000]

# Order matters for the legend (ncol=2, filled column-major): URA-L-BFGS and
# Alt N=1 in column 1, Alt N=10 and N=100 in column 2.
_MARKER_COLOR = {
    "URA-L-BFGS": dict(color="C0", marker="o"),
    ALT_LABELS[1]: dict(color="C1", marker="s"),
    ALT_LABELS[10]: dict(color="C2", marker="^"),
    ALT_LABELS[100]: dict(color="C3", marker="v"),
}
METHOD_STYLE = {
    label: dict(**mc, safe=safe_name(label)) for label, mc in _MARKER_COLOR.items()
}

DISPLAY_LABEL = {
    ALT_LABELS[n]: rf"Alternating ($c_{{\mathrm{{max}}}}={n}$)" for n in ALT_N_PLOTTED
}

# Every method here is L-BFGS-family, so all get the dotted gradient-calls
# overlay (same rule as plot_vary_dy.py's ablation mode).
GRAD_OVERLAY_LABELS = set(METHOD_STYLE)


def plot(
    df,
    out_path: str,
    budget_cap: float,
    cond_exps: list[int],
    dim_ys: list[int],
    visible_methods: set[str] | None = None,
):
    """Plot all methods; those not in visible_methods (if given) are still
    drawn -- so axis limits, ticks and legend layout are identical -- but
    their lines/bands/markers and legend entries are hidden (same mechanism
    as plot_vary_dy.plot)."""
    methods = [m for m in METHOD_STYLE if m in df["method"].unique()]
    kappas = [10.0**e for e in cond_exps]

    # Same per-panel size rule as plot_vary_dy.py: figsize=(7.6 * ncols / 3, 4.4).
    fig, axes = plt.subplots(
        2, len(dim_ys), figsize=(7.6 * len(dim_ys) / 3, 4.4), sharey="row", squeeze=False
    )

    for col, dim_y in enumerate(dim_ys):
        ax_rate = axes[0, col]
        ax_eval = axes[1, col]
        sub = df[df["dim_y"] == dim_y]

        for method in methods:
            style = METHOD_STYLE[method]
            m_sub = sub[sub["method"] == method]
            if m_sub.empty:
                continue
            artists_before = set(ax_rate.get_children()) | set(ax_eval.get_children())

            agg = (
                m_sub.groupby("kappa")["total_calls_plot"]
                .agg(
                    median="median",
                    q25=lambda x: x.quantile(0.25),
                    q75=lambda x: x.quantile(0.75),
                )
                .reindex(kappas)
            )
            conv = (
                m_sub.groupby("kappa")["converged"]
                .agg(n_converged="sum", n_total="count")
                .reindex(kappas)
            )
            # Drop conditions this method has no results for (e.g. URA-L-BFGS
            # was only run at kappa = 1 and 1e4), rather than plotting NaN gaps.
            has = conv["n_total"].notna().values
            ks = np.array(kappas)[has]
            median = agg["median"].values[has]
            q25 = agg["q25"].values[has]
            q75 = agg["q75"].values[has]
            n_conv = conv["n_converged"].values[has]
            n_tot = conv["n_total"].values[has]
            success_rate = n_conv / n_tot
            any_failed = n_conv < n_tot

            ax_rate.plot(
                ks,
                success_rate,
                color=style["color"],
                marker=style["marker"],
                linewidth=1.8,
                markersize=8,
            )
            ax_eval.plot(
                ks,
                median,
                color=style["color"],
                marker=style["marker"],
                linewidth=1.8,
                markersize=8,
            )
            ax_eval.fill_between(ks, q25, q75, color=style["color"], alpha=0.15)
            # Open markers where not all seeds converged
            if any_failed.any():
                ax_eval.plot(
                    ks[any_failed],
                    median[any_failed],
                    marker=style["marker"],
                    color=style["color"],
                    linestyle="none",
                    markersize=8,
                    markerfacecolor="white",
                    markeredgewidth=1.5,
                )

            # Dotted overlay: gradient calls (instead of total f-calls) to
            # converge. Same color, no markers/band, no separate legend entry.
            if method in GRAD_OVERLAY_LABELS:
                grad_agg = (
                    m_sub.groupby("kappa")["grad_calls_plot"]
                    .median()
                    .reindex(kappas)
                    .values[has]
                )
                ax_eval.plot(
                    ks, grad_agg, color=style["color"], linestyle=":", linewidth=1.8
                )

            if visible_methods is not None and method not in visible_methods:
                for artist in ax_rate.get_children() + ax_eval.get_children():
                    if artist not in artists_before:
                        artist.set_visible(False)

        ax_rate.set_title(rf"$d_y={dim_y}$")
        ax_rate.set_ylim(-0.05, 1.05)
        ax_eval.set_yscale("log")
        ax_eval.axhline(budget_cap, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
        ax_eval.set_xlabel(r"Condition number $\kappa(\boldsymbol{A})$")
        for ax in (ax_rate, ax_eval):
            ax.set_xscale("log")
            ax.set_xticks(kappas)
            ax.set_xticklabels(
                ["1" if e == 0 else rf"$10^{{{e}}}$" for e in cond_exps]
            )
            ax.tick_params(axis="x", which="minor", bottom=False, top=False)
            ax.grid(True, which="both", alpha=0.3)

    axes[0, 0].set_ylabel("Success rate")
    axes[1, 0].set_ylabel("Total FEs")

    # Custom legend: filled marker + unfilled marker per method, no line
    legend_handles = []
    legend_labels = []
    for method in methods:
        style = METHOD_STYLE[method]
        filled = Line2D(
            [0],
            [0],
            linestyle="none",
            marker=style["marker"],
            color=style["color"],
            markerfacecolor=style["color"],
            markersize=8,
        )
        unfilled = Line2D(
            [0],
            [0],
            linestyle="none",
            marker=style["marker"],
            color=style["color"],
            markerfacecolor="white",
            markeredgewidth=1.5,
            markersize=8,
        )
        if visible_methods is not None and method not in visible_methods:
            filled.set_visible(False)
            unfilled.set_visible(False)
        legend_handles.append((filled, unfilled))
        legend_labels.append(DISPLAY_LABEL.get(method, method))

    fig.tight_layout(rect=[0, 0.1, 1, 1])
    legend = fig.legend(
        legend_handles,
        legend_labels,
        handler_map={tuple: HandlerTuple(ndivide=None, pad=0.5)},
        loc="lower center",
        ncol=(len(legend_handles) + 1) // 2,
        fontsize=9,
        bbox_to_anchor=(0.5, 0.01),
        frameon=True,
    )
    if visible_methods is not None:
        for method, text in zip(methods, legend.get_texts()):
            if method not in visible_methods:
                # alpha=0 rather than set_visible(False): invisible Text has a
                # zero-size extent, which would shrink the legend box.
                text.set_alpha(0)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved: {out_path}")


def parse_int_list(parser, name: str, value: str, allowed: list[int]) -> list[int]:
    try:
        vals = [int(v) for v in value.split(",") if v.strip()]
    except ValueError:
        parser.error(f"{name} must be comma-separated integers, got {value!r}")
    if not vals or any(v not in allowed for v in vals):
        parser.error(f"{name} must be a non-empty subset of {allowed}, got {vals}")
    return vals


def main():
    parser = argparse.ArgumentParser(
        description="Plot URA-L-BFGS vs the alternating CMA-ES/L-BFGS baseline vs kappa(A)"
    )
    parser.add_argument(
        "results_dir",
        nargs="?",
        default=DATA_DIR_DEFAULT,
        help=f"Path to linear-coupling results directory (default: {DATA_DIR_DEFAULT})",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=THRESHOLD_DEFAULT,
        help=f"Convergence threshold (default: {THRESHOLD_DEFAULT})",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="plot_vary_dy_alt.pdf",
        help="Output file (default: plot_vary_dy_alt.pdf)",
    )
    parser.add_argument(
        "--budget-cap",
        type=float,
        default=BUDGET_CAP_DEFAULT,
        help=(
            "Function evaluation budget the sweep was run with (default: "
            f"{BUDGET_CAP_DEFAULT:.0f}); non-converged runs are plotted at this value."
        ),
    )
    parser.add_argument(
        "--cond-exps",
        type=str,
        default=",".join(map(str, COND_EXPS)),
        help=(
            "Comma-separated base-10 exponents of kappa(A) for the x-axis, a "
            f"subset of {COND_EXPS} (default: all)."
        ),
    )
    parser.add_argument(
        "--dim-ys",
        type=str,
        default=",".join(map(str, DIM_YS_DEFAULT)),
        help=(
            "Comma-separated d_y values, one column each, a subset of "
            f"{DIM_Y_LIST} (default: {','.join(map(str, DIM_YS_DEFAULT))})."
        ),
    )
    args = parser.parse_args()
    cond_exps = parse_int_list(parser, "--cond-exps", args.cond_exps, COND_EXPS)
    dim_ys = parse_int_list(parser, "--dim-ys", args.dim_ys, DIM_Y_LIST)

    label_to_kappa = {f"qcoupling_{cond_label(e)}": 10.0**e for e in cond_exps}
    df = load_results(
        Path(args.results_dir),
        args.threshold,
        args.budget_cap,
        list(label_to_kappa),
        METHOD_STYLE,
    )
    df = df[df["dim_y"].isin(dim_ys)] if not df.empty else df
    if df.empty:
        print("No results found.")
        return
    df = df.assign(kappa=df["prob_label"].map(label_to_kappa))

    print(f"Loaded {len(df)} trial records.")
    print(
        df.groupby(["method", "dim_y", "prob_label"])["converged"]
        .agg(["sum", "count"])
        .to_string()
    )

    plot(df, args.out, args.budget_cap, cond_exps, dim_ys)


if __name__ == "__main__":
    main()
