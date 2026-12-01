"""Plot how well URA-L-BFGS's upper-level rankings match the true rankings over
whole runs, for the 4 ablation modes and d_y in {30, 100, 300, 1000}
(qcoupling_cond1e4).

After every outer iteration, logs Kendall tau between the ranking URA actually
hands CMA-ES (argsort of f_upper_min, after its real early stop) and the true
ranking by f(x, y*(x)) = 1/2 ||x||^2, together with the iteration index and the
total FEs used so far. Per trial, tau is averaged within bins of equal width
on the plotted x-axis (--x: upper-level iteration or total FEs; --xscale: log
or linear); each panel shows the median / IQR across trials, for bins where at
least half the trials are still running. Modes differ in both color and
line style, so the figure stays readable in greyscale.

Problem, solver settings and seeds mirror run_linear_coupling.py, so
(d_y, mode, trial) here is the same run as
run_linear_coupling.py --dim-y d_y --trial trial --ablation mode.

Each (d_y, mode, trial) run is saved to its own CSV under --data-dir as soon as
it finishes; existing CSVs are skipped, so an interrupted sweep resumes where
it left off. --replot only reads the CSVs.

Usage:
    uv run python plot_ranking_tau_vary_dy.py [--dims 30,100,300,1000]
        [--modes full,no-es,no-ws,no-es-no-ws] [--trials 20] [--jobs N]
        [--max-f-calls 1000000] [--zero-coupling] [--data-dir DIR] [--replot]
        [--x iteration|fes] [--xscale log|linear] [--out plot_ranking_tau_vary_dy.pdf]
"""

import argparse
import glob
import os
from multiprocessing import Pool

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scienceplots  # noqa: F401
from matplotlib.lines import Line2D
from run_linear_coupling import (
    _ABLATION_LBFGS_KWARGS,
    ABLATION_MODES,
    BOUND,
    DATA_DIR,
    DIM_X,
    make_quadratic_coupling,
)
from scipy.stats import kendalltau

from ura.bilevel_cma import BilevelCMALBFGS

plt.style.use(["science", "grid", "bright"])

DIMS_DEFAULT = "30,100,300,1000"
CONDITION = 1e4
N_BINS = 40
LINEWIDTH = 2.0

# Same colors / legend text as plot_vary_dy.py's --ablation mode, plus a
# distinct dash pattern per mode for greyscale. Order matters for the legend:
# ncol=2 fills column-major.
# The two no-es modes both run every inner solve to completion, so their curves
# nearly coincide: they share one dash pattern, phase-shifted by half a period,
# so overlapping stretches read as alternating C1/C3 dashes instead of one
# hiding the other. Full and no-ws stay far apart and keep solid / dotted.
_DASH = 3.0
MODE_STYLE = {
    "full": dict(color="C0", linestyle="-", label="Full"),
    "no-es": dict(color="C1", linestyle=(0, (_DASH, _DASH)), label="No early stopping"),
    "no-ws": dict(color="C2", linestyle=(0, (1, 1.5)), label="No warm starting"),
    "no-es-no-ws": dict(
        color="C3",
        linestyle=(_DASH, (_DASH, _DASH)),
        label="No early stopping, no warm starting",
    ),
}


def build_problem(dim_y: int, zero_coupling: bool):
    """Reconstruct run_linear_coupling.py's problem for dim_y (same RNG stream)."""
    rng = np.random.default_rng(42)
    C_mat, _ = np.linalg.qr(rng.standard_normal((dim_y, DIM_X)))
    _Q_R, _R_R = np.linalg.qr(rng.standard_normal((dim_y, dim_y)))
    R_inner = _Q_R * np.sign(np.diag(_R_R))
    if zero_coupling:
        C_mat = np.zeros_like(C_mat)
    f_upper, _, df_lower, _ = make_quadratic_coupling(CONDITION, dim_y, C_mat, R_inner)
    # Same w / A as make_quadratic_coupling builds internally.
    w = np.logspace(0, np.log10(CONDITION), dim_y)
    sqrtA = R_inner.T @ (np.sqrt(w)[:, None] * R_inner)
    return f_upper, df_lower, sqrtA


def task_csv(data_dir: str, dim_y: int, mode: str, trial: int, prefix: str) -> str:
    return os.path.join(data_dir, f"x{DIM_X}_y{dim_y}_{prefix}_cond1e4_{mode}_trial{trial:02d}.csv")


def make_solver(dim_y: int, trial_idx: int, mode: str, zero_coupling: bool, max_f_calls: int):
    f_upper, df_lower, _ = build_problem(dim_y, zero_coupling)
    # Same kwargs run_single_trial passes to URA-L-BFGS for this ablation mode.
    return BilevelCMALBFGS(
        f_upper=f_upper,
        f_lower=None,
        dim_x=DIM_X,
        dim_y=dim_y,
        xb=np.array([[-BOUND] * DIM_X, [BOUND] * DIM_X]),
        yb=np.array([[-BOUND] * dim_y, [BOUND] * dim_y]),
        df_lower=df_lower,
        single_objective=True,
        variance_update_x=True,
        true_upper_min=0.0,
        random_seed=trial_idx,
        cmax=None,
        max_iter=10**18,
        max_f_calls=max_f_calls,
        n_omega=1,
        gap_window_size_x=60,
        **{**_ABLATION_LBFGS_KWARGS[mode], "restart": True},
    )


def run_one(task) -> None:
    dim_y, mode, trial_idx, max_f_calls, zero_coupling, path = task
    opt = make_solver(dim_y, trial_idx, mode, zero_coupling, max_f_calls)

    log = []
    ura = opt.ura

    def logged_ura():
        out = ura()
        tau, _ = kendalltau(opt.f_upper_min, 0.5 * np.sum(opt.x**2, axis=1))
        log.append((len(log) + 1, opt.total_f_calls, tau))
        return out

    opt.ura = logged_ura  # optimize() calls self.ura(), so this takes precedence
    opt.optimize()
    iters, fes, taus = zip(*log)
    pd.DataFrame(
        {
            "dim_y": dim_y,
            "mode": mode,
            "trial": trial_idx,
            "iteration": iters,
            "total_fes": fes,
            "tau": taus,
        }
    ).to_csv(path, index=False)
    print(f"  done: d_y={dim_y} mode={mode} trial={trial_idx} iters={len(log)}")


X_AXES = {
    "iteration": ("iteration", "Upper-level iteration"),
    "fes": ("total_fes", "Total FEs"),
}


def plot(
    df: pd.DataFrame, dims: list[int], out_path: str, x_axis: str = "iteration", xscale: str = "log"
) -> None:
    x_col, x_label = X_AXES[x_axis]
    lo, hi = df[x_col].min(), df[x_col].max()
    # Bins are equal-width in the plotted scale, so each bin gets equal room on the axis.
    if xscale == "log":
        edges = np.logspace(np.log10(lo), np.log10(hi), N_BINS + 1)
        centers = np.sqrt(edges[:-1] * edges[1:])
    else:
        edges = np.linspace(lo, hi, N_BINS + 1)
        centers = 0.5 * (edges[:-1] + edges[1:])

    # Same geometry as plot_vary_dy.py (2x2 panels, common legend underneath).
    fig, axes = plt.subplots(2, 2, figsize=(7.6 * 2 / 3, 4.4), sharex=True, sharey=True)
    for ax, dim_y in zip(axes.flat, dims):
        for mode, style in MODE_STYLE.items():
            sub = df[(df["dim_y"] == dim_y) & (df["mode"] == mode)]
            if sub.empty:
                continue
            n_trials = sub["trial"].nunique()
            # Per-trial mean tau in each iteration bin (NaN where the trial has no iteration there).
            binned = (
                sub.assign(bin=np.clip(np.digitize(sub[x_col], edges) - 1, 0, N_BINS - 1))
                .groupby(["trial", "bin"])["tau"]
                .mean()
                .unstack("trial")
                .reindex(range(N_BINS))
            )
            keep = (binned.notna().sum(axis=1) >= max(1, n_trials / 2)).to_numpy()
            x = centers[keep]
            ax.plot(
                x,
                binned.median(axis=1)[keep],
                color=style["color"],
                linestyle=style["linestyle"],
                linewidth=LINEWIDTH,
            )
            ax.fill_between(
                x,
                binned.quantile(0.25, axis=1)[keep],
                binned.quantile(0.75, axis=1)[keep],
                color=style["color"],
                alpha=0.15,
                linewidth=0,
            )
        # Thin solid line (not dashed) so it can't be mistaken for a mode.
        ax.axhline(0, color="gray", linewidth=0.8, alpha=0.6)
        ax.set_title(rf"$d_y={dim_y}$")
        ax.set_xscale(xscale)
        if xscale == "linear" and x_axis == "fes":
            ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0))
        ax.set_ylim(-1.05, 1.05)
        ax.grid(True, which="both", alpha=0.3)

    for ax in axes[1, :]:
        ax.set_xlabel(x_label)
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$\tau$ vs. true rankings")

    legend_handles = [
        Line2D(
            [0],
            [0],
            color=style["color"],
            linestyle=style["linestyle"],
            linewidth=LINEWIDTH,
        )
        for style in MODE_STYLE.values()
    ]
    fig.tight_layout(rect=[0, 0.1, 1, 1])
    fig.legend(
        legend_handles,
        [style["label"] for style in MODE_STYLE.values()],
        loc="lower center",
        ncol=2,
        fontsize=9,
        bbox_to_anchor=(0.5, 0.01),
        frameon=True,
        handlelength=3,  # long enough to show each dash pattern
    )
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved: {out_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dims", default=DIMS_DEFAULT)
    parser.add_argument("--modes", default=",".join(ABLATION_MODES))
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--jobs", type=int, default=os.cpu_count())
    parser.add_argument("--max-f-calls", type=int, default=10**6)
    parser.add_argument("--zero-coupling", action="store_true")
    parser.add_argument("--data-dir", default=os.path.join(DATA_DIR, "ranking_tau"))
    parser.add_argument(
        "--replot", action="store_true", help="Skip the runs and replot from the saved CSVs"
    )
    parser.add_argument(
        "--x", choices=list(X_AXES), default="iteration", help="x-axis quantity (default: iteration)"
    )
    parser.add_argument(
        "--xscale", choices=["log", "linear"], default="log", help="x-axis scale (default: log)"
    )
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    dims = [int(d) for d in args.dims.split(",")]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    prefix = "qdecoupled" if args.zero_coupling else "qcoupling"
    out_path = args.out or "plot_ranking_tau_vary_dy" + (
        "_decoupled" if args.zero_coupling else ""
    ) + ".pdf"
    os.makedirs(args.data_dir, exist_ok=True)

    if not args.replot:
        # Largest d_y and the cold-start modes (which use the whole budget)
        # first, so the long tasks don't straggle at the end of the pool.
        tasks = [
            (d, m, t, args.max_f_calls, args.zero_coupling, task_csv(args.data_dir, d, m, t, prefix))
            for d in sorted(dims, reverse=True)
            for m in sorted(modes, key=lambda m: "no-ws" not in m)
            for t in range(args.trials)
        ]
        todo = [t for t in tasks if not os.path.exists(t[-1])]
        print(f"{len(tasks) - len(todo)} of {len(tasks)} runs already saved; running {len(todo)}")
        with Pool(args.jobs) as pool:
            pool.map(run_one, todo, chunksize=1)

    paths = [
        p
        for d in dims
        for p in glob.glob(os.path.join(args.data_dir, f"x{DIM_X}_y{d}_{prefix}_cond1e4_*.csv"))
    ]
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    df = df[df["mode"].isin(modes)]
    plot(df, dims, out_path, x_axis=args.x, xscale=args.xscale)


if __name__ == "__main__":
    main()
