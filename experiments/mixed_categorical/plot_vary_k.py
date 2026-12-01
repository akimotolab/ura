"""Plot function evaluations vs K for CatCMA, ICatCMA, and BilevelASNG.

Reads results from a vary_k experiment directory and plots, per anisotropy condition,
the number of function evaluations required to reach f_acc <= threshold.
Runs that did not converge are marked with an open marker at the budget cap.

Usage:
    uv run python plot_vary_k.py <vary_k_output_dir> [--threshold 1e-6] [--out plot.pdf]
        [--budget-cap 1000000]

--budget-cap must match the --max-f-eval the sweep was actually run with
(run_vary_k.sh / run_experiment_multi.py default to 1e6); it is not read from
the result files.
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
    "asng": dict(color="C0", marker="v", label="URA"),
    "catcma": dict(color="C1", marker="o", label="CatCMA"),
    "icatcma": dict(color="C2", marker="^", label="ICatCMA"),
}

ANISOTROPY_TITLES = {
    "identity": r"Identity",
    "RE": r"Rotated, $\kappa(\boldsymbol{A}) = 10^{2}$",
    "RE-illcond": r"Rotated, $\kappa(\boldsymbol{A}) = 10^{6}$",
}


def load_results(base_dir: Path, threshold: float, budget_cap: float) -> pd.DataFrame:
    records = []
    for final_file in sorted(base_dir.rglob("*_final.csv")):
        # Path: <base>/<optimizer>/K<k>/<fn_name>/alpha_<a>/cat_..._seed_<s>_final.csv
        parts = final_file.parts
        try:
            opt_idx = parts.index(base_dir.name) + 1
            optimizer = parts[opt_idx]
            k_str = parts[opt_idx + 1]  # e.g. "K3"
            fn_name = parts[opt_idx + 2]  # e.g. "Type-II-multicat-K3-affine-identity"
            alpha_str = parts[opt_idx + 3]  # e.g. "alpha_1"
        except ValueError, IndexError:
            continue

        K = int(k_str.lstrip("K"))
        alpha = int(alpha_str.split("_")[1])

        # Parse anisotropy from fn_name: last segment after final hyphen group
        m = re.search(r"-(identity|RE-illcond|RE)$", fn_name)
        if not m:
            continue
        anisotropy = m.group(1)

        # Parse mapping
        m2 = re.search(r"-K\d+-(affine|tanh|quad|exp)-", fn_name)
        mapping = m2.group(1) if m2 else "unknown"

        # Parse seed from filename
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
                anisotropy=anisotropy,
                mapping=mapping,
                seed=seed,
                f_acc=f_acc,
                f_eval=f_eval,
                converged=converged,
                # Use budget cap for failed runs (for plotting)
                f_eval_plot=f_eval if converged else budget_cap,
            )
        )

    return pd.DataFrame(records)


def plot(df: pd.DataFrame, threshold: float, out_path: str, budget_cap: float) -> None:
    anisotropies = ["identity", "RE", "RE-illcond"]
    optimizers = [o for o in ["catcma", "icatcma", "asng"] if o in df["optimizer"].unique()]
    k_values = sorted(df["K"].unique())

    fig, axes = plt.subplots(2, len(anisotropies), figsize=(8, 5.5), sharey="row")

    for col, aniso in enumerate(anisotropies):
        ax_rate = axes[0, col]
        ax_eval = axes[1, col]
        sub = df[df["anisotropy"] == aniso]

        for opt in optimizers:
            style = OPTIMIZER_STYLE[opt]
            opt_sub = sub[sub["optimizer"] == opt]
            if opt_sub.empty:
                continue

            alphas = sorted(opt_sub["alpha"].unique())

            for i, alpha in enumerate(alphas):
                a_sub = opt_sub[opt_sub["alpha"] == alpha]

                agg = (
                    a_sub.groupby("K")["f_eval_plot"]
                    .agg(
                        median="median",
                        q25=lambda x: x.quantile(0.25),
                        q75=lambda x: x.quantile(0.75),
                    )
                    .reindex(k_values)
                )
                conv = (
                    a_sub.groupby("K")["converged"]
                    .agg(n_converged="sum", n_total="count")
                    .reindex(k_values)
                )

                ks = agg.index.values
                median = agg["median"].values
                q25 = agg["q25"].values
                q75 = agg["q75"].values
                success_rate = (conv["n_converged"] / conv["n_total"]).values
                all_converged = (conv["n_converged"] == conv["n_total"]).values
                any_failed = ~all_converged

                line_alpha = 1.0 if i == 0 or len(alphas) == 1 else 0.35
                lw = 1.8 if i == 0 or len(alphas) == 1 else 0.9
                label = style["label"] + (f" α={alpha}" if len(alphas) > 1 else "")

                ax_rate.plot(
                    ks,
                    success_rate,
                    color=style["color"],
                    marker=style["marker"],
                    linewidth=lw,
                    alpha=line_alpha,
                    label=label,
                    markersize=8,
                )

                ax_eval.semilogy(
                    ks,
                    median,
                    color=style["color"],
                    marker=style["marker"],
                    linewidth=lw,
                    alpha=line_alpha,
                    label=label,
                    markersize=8,
                )
                ax_eval.fill_between(
                    ks,
                    q25,
                    q75,
                    color=style["color"],
                    alpha=0.15 * line_alpha,
                )
                # Open markers where not all seeds converged
                if any_failed.any():
                    ax_eval.semilogy(
                        ks[any_failed],
                        median[any_failed],
                        marker=style["marker"],
                        color=style["color"],
                        linestyle="none",
                        markersize=8,
                        markerfacecolor="white",
                        markeredgewidth=1.5,
                    )

        ax_rate.set_title(ANISOTROPY_TITLES.get(aniso, aniso))
        ax_rate.set_ylim(-0.05, 1.05)
        ax_rate.set_xticks(k_values)
        ax_rate.tick_params(axis="x", which="minor", bottom=False)
        ax_rate.grid(True, which="both", alpha=0.3)

        ax_eval.set_xlabel("Number of categories $K$")
        ax_eval.set_xticks(k_values)
        ax_eval.tick_params(axis="x", which="minor", bottom=False)
        ax_eval.axhline(budget_cap, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
        ax_eval.grid(True, which="both", alpha=0.3)

    axes[0, 0].set_ylabel("Success rate")
    axes[1, 0].set_ylabel("Function evaluations")

    # Custom legend: filled marker + unfilled marker per method, no line
    legend_handles = []
    legend_labels = []
    for opt in optimizers:
        style = OPTIMIZER_STYLE[opt]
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
        legend_handles.append((filled, unfilled))
        legend_labels.append(style["label"])

    fig.tight_layout(rect=[0, 0.06, 1, 1])
    fig.legend(
        legend_handles,
        legend_labels,
        handler_map={tuple: HandlerTuple(ndivide=None, pad=0.5)},
        loc="lower center",
        ncol=len(legend_handles),
        fontsize=9,
        bbox_to_anchor=(0.5, 0.01),
        frameon=True,
    )
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved: {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Plot vary-K experiment results")
    parser.add_argument("results_dir", help="Path to vary_k output directory")
    parser.add_argument(
        "--threshold",
        type=float,
        default=THRESHOLD_DEFAULT,
        help=f"Convergence threshold (default: {THRESHOLD_DEFAULT})",
    )
    parser.add_argument(
        "--out", type=str, default="plot_vary_k.pdf", help="Output file (default: plot_vary_k.pdf)"
    )
    parser.add_argument(
        "--budget-cap",
        type=float,
        default=BUDGET_CAP_DEFAULT,
        help=(
            "Function evaluation budget the sweep was run with (default: "
            f"{BUDGET_CAP_DEFAULT:.0f}). Must match --max-f-eval passed to the sweep; "
            "non-converged runs are plotted at this value."
        ),
    )
    args = parser.parse_args()

    base_dir = Path(args.results_dir)
    df = load_results(base_dir, args.threshold, args.budget_cap)

    if df.empty:
        print("No results found.")
        return

    print(f"Loaded {len(df)} result files.")
    print(
        df.groupby(["optimizer", "K", "anisotropy"])["converged"].agg(["sum", "count"]).to_string()
    )

    plot(df, args.threshold, args.out, args.budget_cap)


if __name__ == "__main__":
    main()
