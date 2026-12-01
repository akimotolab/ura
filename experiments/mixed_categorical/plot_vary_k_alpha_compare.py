"""Plot CatCMA vs. bilevel (URA/asng), K=5, identity, vs. func_alpha in
{0, 1, 2, 4, 8, 16, 32, 64, 128}.

Reads a single vary_alpha result directory produced by run_vary_alpha.sh
(catcma+asng only, K=5 fixed, identity only, alpha swept) and plots the number
of function evaluations required to reach f_acc <= threshold.

alpha is plotted as categorical x-axis labels ("0", "1", "2", ..., "128") in
ascending order, rather than a true log-scale numeric axis, since alpha=0
cannot be placed on a log scale.

Color encodes optimizer (catcma vs. asng). Runs that did not converge are
marked with an open marker at the budget cap.

Usage:
    uv run python plot_vary_k_alpha_compare.py <vary_alpha_output_dir> \
        [--threshold 1e-6] [--out plot.pdf] [--budget-cap 1000000]

--budget-cap must match the --max-f-eval the sweep was actually run with;
it is not read from the result files.
"""

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D

plt.style.use(["science", "grid", "bright"])

THRESHOLD_DEFAULT = 1e-6
BUDGET_CAP_DEFAULT = 1_000_000

OPTIMIZER_STYLE = {
    "asng": dict(color="C0", marker="v", label="URA (bilevel)"),
    "catcma": dict(color="C1", marker="o", label="CatCMA"),
}
ALPHA_ORDER = [0, 1, 2, 4, 8, 16, 32, 64, 128]


def load_results(base_dir: Path, threshold: float, budget_cap: float) -> pd.DataFrame:
    records = []
    for final_file in sorted(base_dir.rglob("*_final.csv")):
        # Path: <base>/<optimizer>/K<k>/<fn_name>/alpha_<a>/cat_..._seed_<s>_final.csv
        parts = final_file.parts
        try:
            opt_idx = parts.index(base_dir.name) + 1
            optimizer = parts[opt_idx]
            k_str = parts[opt_idx + 1]  # e.g. "K5"
            fn_name = parts[opt_idx + 2]  # e.g. "Type-II-multicat-K5-affine-identity"
            alpha_str = parts[opt_idx + 3]  # e.g. "alpha_16"
        except (ValueError, IndexError):
            continue

        if optimizer not in OPTIMIZER_STYLE:
            continue

        K = int(k_str.lstrip("K"))
        alpha = int(alpha_str.split("_")[1])
        if alpha not in ALPHA_ORDER:
            continue

        m = re.search(r"-(identity|RE-illcond|RE)$", fn_name)
        if not m or m.group(1) != "identity":
            continue

        m3 = re.search(r"seed_(\d+)_final", final_file.name)
        seed = int(m3.group(1)) if m3 else 0

        df = pd.read_csv(final_file)
        f_acc = df["f_acc"].iloc[0]
        f_eval = df["f_eval"].iloc[0]
        converged = f_acc <= threshold

        records.append(
            dict(
                optimizer=optimizer,
                K=K,
                alpha=alpha,
                seed=seed,
                f_acc=f_acc,
                f_eval=f_eval,
                converged=converged,
                f_eval_plot=f_eval if converged else budget_cap,
            )
        )

    return pd.DataFrame(records)


def plot(df: pd.DataFrame, out_path: str, budget_cap: float) -> None:
    optimizers = [o for o in OPTIMIZER_STYLE if o in df["optimizer"].unique()]
    alphas = [a for a in ALPHA_ORDER if a in df["alpha"].unique()]
    x_pos = list(range(len(alphas)))  # categorical positions for alpha labels
    x_of_alpha = dict(zip(alphas, x_pos))

    fig, (ax_rate, ax_eval) = plt.subplots(1, 2, figsize=(7, 3.2))

    for opt in optimizers:
        style = OPTIMIZER_STYLE[opt]
        opt_sub = df[df["optimizer"] == opt]
        if opt_sub.empty:
            continue

        agg = (
            opt_sub.groupby("alpha")["f_eval_plot"]
            .agg(median="median", q25=lambda x: x.quantile(0.25), q75=lambda x: x.quantile(0.75))
            .reindex(alphas)
        )
        conv = (
            opt_sub.groupby("alpha")["converged"]
            .agg(n_converged="sum", n_total="count")
            .reindex(alphas)
        )

        xs = [x_of_alpha[a] for a in alphas]
        median = agg["median"].values
        q25 = agg["q25"].values
        q75 = agg["q75"].values
        success_rate = (conv["n_converged"] / conv["n_total"]).values
        any_failed = (conv["n_converged"] != conv["n_total"]).values

        ax_rate.plot(
            xs, success_rate, color=style["color"], marker=style["marker"],
            linewidth=1.8, label=style["label"], markersize=8,
        )

        ax_eval.semilogy(
            xs, median, color=style["color"], marker=style["marker"],
            linewidth=1.8, label=style["label"], markersize=8,
        )
        ax_eval.fill_between(xs, q25, q75, color=style["color"], alpha=0.15)
        if any_failed.any():
            xs_arr = pd.Series(xs).values
            ax_eval.semilogy(
                xs_arr[any_failed], median[any_failed], marker=style["marker"],
                color=style["color"], linestyle="none", markersize=8,
                markerfacecolor="white", markeredgewidth=1.5,
            )

    alpha_labels = [str(a) for a in alphas]

    ax_rate.set_title("Identity, $K=5$")
    ax_rate.set_ylim(-0.05, 1.05)
    ax_rate.set_xticks(x_pos)
    ax_rate.set_xticklabels(alpha_labels)
    ax_rate.grid(True, which="both", alpha=0.3)
    ax_rate.set_xlabel("$a$")
    ax_rate.set_ylabel("Success rate")

    ax_eval.set_title("Identity, $K=5$")
    ax_eval.set_xticks(x_pos)
    ax_eval.set_xticklabels(alpha_labels)
    ax_eval.axhline(budget_cap, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
    ax_eval.grid(True, which="both", alpha=0.3)
    ax_eval.set_xlabel("$a$")
    ax_eval.set_ylabel("Function evaluations")

    # Legend: one entry per optimizer (filled + unfilled marker, no line)
    legend_handles = []
    legend_labels = []
    for opt in optimizers:
        style = OPTIMIZER_STYLE[opt]
        filled = Line2D(
            [0], [0], linestyle="none", marker=style["marker"], color=style["color"],
            markerfacecolor=style["color"], markersize=8,
        )
        unfilled = Line2D(
            [0], [0], linestyle="none", marker=style["marker"], color=style["color"],
            markerfacecolor="white", markeredgewidth=1.5, markersize=8,
        )
        legend_handles.append((filled, unfilled))
        legend_labels.append(style["label"])

    fig.tight_layout(rect=[0, 0.12, 1, 1])
    fig.legend(
        legend_handles, legend_labels,
        handler_map={tuple: HandlerTuple(ndivide=None, pad=0.5)},
        loc="lower center", ncol=len(legend_handles), fontsize=9,
        bbox_to_anchor=(0.5, 0.0), frameon=True,
    )
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved: {out_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Plot CatCMA vs. bilevel vs. alpha, K=5, identity only"
    )
    parser.add_argument("results_dir", help="Path to run_vary_alpha.sh output directory")
    parser.add_argument("--threshold", type=float, default=THRESHOLD_DEFAULT)
    parser.add_argument("--out", type=str, default="plot_vary_alpha_compare.pdf")
    parser.add_argument("--budget-cap", type=float, default=BUDGET_CAP_DEFAULT)
    args = parser.parse_args()

    df = load_results(Path(args.results_dir), args.threshold, args.budget_cap)

    if df.empty:
        print("No results found.")
        return

    print(f"Loaded {len(df)} result files.")
    print(df.groupby(["optimizer", "alpha"])["converged"].agg(["sum", "count"]).to_string())

    plot(df, args.out, args.budget_cap)


if __name__ == "__main__":
    main()
