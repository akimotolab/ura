"""
Usage:
    uv run python plot_ura_diagnostic.py --config config/asng_5_5_k5_warm_earlystop.yaml \
        --seed 5 --warmup-iters 3 --cat-k 5 --generations 80 --cmax-values 1,5,10,20 --out plot_ura_diagnostic.pdf
"""

import argparse
from functools import partial

import matplotlib.pyplot as plt
import numpy as np
import scienceplots  # noqa: F401
from config_multi import MultiCatConfig
from scipy.stats import kendalltau

from ura.benchmarks.mixed_categorical_multi import (
    cat_f_multicat,
    generate_matrices_multicat,
    interaction_type_II_multicat_from_index,
)
from ura.bilevel_asng import BilevelASNG, MyDdCma, onehot_to_binary

plt.style.use(["science", "grid", "bright"])

# Tol "muted" qualitative palette (CVD-safe, fixed hue order)
PALETTE = [
    "#332288",
    "#88CCEE",
    "#44AA99",
    "#117733",
    "#999933",
    "#DDCC77",
    "#CC6677",
    "#882255",
    "#AA4499",
]


def compute_trajectories(opt, unique_x, lambda_y, generations, seed_rng):
    """Mirrors ura()'s inner loop generation-by-generation, including the Vymin/Cymax
    early-exit checks - once a candidate halts, its trajectory freezes (matching h[i]
    becoming False in the real code) rather than continuing to sample indefinitely.
    """
    n_unique = len(unique_x)
    fx_arr_unique = np.array([[opt.eval_lower(x, y) for y in opt.y] for x in unique_x])
    k_min_unique = np.argmin(fx_arr_unique, axis=1)
    baseline_f = np.min(fx_arr_unique, axis=1).copy()

    cma_instances = [
        MyDdCma(
            opt.y_mean[k_min_unique[i]],
            opt.D_y[k_min_unique[i]],
            lambda_y,
            random_seed=opt.rng.integers(999999),
        )
        for i in range(n_unique)
    ]
    for i in range(n_unique):
        cma_instances[i].set_dynamic_parameters(
            opt.init_matrix[k_min_unique[i]],
            opt.init_S[k_min_unique[i]],
            opt.init_sigma[k_min_unique[i]],
        )

    current_best = baseline_f.copy()
    f_traj = np.zeros((n_unique, generations + 1))
    f_traj[:, 0] = baseline_f
    improve_flags = np.zeros((n_unique, generations), dtype=bool)
    active = np.ones(n_unique, dtype=bool)
    halt_gen = np.full(n_unique, generations, dtype=int)  # generation each candidate froze at
    halt_reason = [None] * n_unique

    for gen in range(generations):
        for i in range(n_unique):
            if not active[i]:
                continue
            cma = cma_instances[i]
            urax, uray, uraz = cma.sample()
            fy = np.array([opt.eval_lower(unique_x[i], y) for y in urax])
            min_fy = np.min(fy)
            if min_fy <= current_best[i]:
                current_best[i] = min_fy
                improve_flags[i, gen] = True
            cma.update(np.argsort(fy), urax, uray, uraz)
            log_det_D = np.sum(np.log(cma.D))
            cma.D /= np.exp(log_det_D / len(cma.D))
            cma.sigma *= np.exp(log_det_D / len(cma.D))

            if cma.S.max() / cma.S.min() > opt.Cymax:
                active[i] = False
                halt_gen[i] = gen + 1
                halt_reason[i] = "Cymax"
                continue

            cma.D = np.minimum(cma.D, 2 / cma.sigma)  # yb is None (unbounded) case

            if cma.coordinate_std.max() < opt.Vymin and (gen + 1) >= opt.Tmin:
                active[i] = False
                halt_gen[i] = gen + 1
                halt_reason[i] = "Vymin"
        f_traj[:, gen + 1] = current_best

    return baseline_f, f_traj, improve_flags, halt_gen, halt_reason


def simulate_trigger(cmax, tau_thr, max_iter_lower, improve_flags, f_traj, baseline_f, halt_gen):
    """halt_gen[i]: generation at which candidate i stops on its own (Vymin/Cymax),
    independent of cmax - a candidate can't be advanced past this point regardless
    of whether it has accumulated cmax improvements yet.
    """
    n_unique, generations = improve_flags.shape
    caps = np.minimum(max_iter_lower, np.minimum(generations, halt_gen))
    cursor = np.zeros(n_unique, dtype=int)  # generations consumed so far
    prev_vals = baseline_f.copy()

    while True:
        round_end = np.zeros(n_unique, dtype=int)
        for i in range(n_unique):
            g, found = cursor[i], 0
            while g < caps[i] and found < cmax:
                if improve_flags[i, g]:
                    found += 1
                g += 1
            round_end[i] = g
        cursor = round_end
        cur_vals = np.array([f_traj[i, round_end[i]] for i in range(n_unique)])
        tau, _ = kendalltau(cur_vals, prev_vals)
        shared_boundary = round_end.max()
        exhausted = np.all(round_end >= caps)  # every candidate hit its own cap (h.any()==False)
        if tau > tau_thr or exhausted:
            return shared_boundary, tau, exhausted
        prev_vals = cur_vals


def main():
    parser = argparse.ArgumentParser(
        description="Plot per-candidate URA convergence trajectories vs. cmax"
    )
    parser.add_argument("--config", type=str, default="config/asng_5_5_k5_warm_earlystop.yaml")
    parser.add_argument("--seed", type=int, default=5)
    parser.add_argument("--cat-k", type=int, default=5)
    parser.add_argument(
        "--generations", type=int, default=80, help="Generations to run each candidate"
    )
    parser.add_argument("--cmax-values", type=str, default="1,5,10,20")
    parser.add_argument(
        "--max-iter-lower", type=int, default=None, help="Override config's max_iter_lower"
    )
    parser.add_argument(
        "--warmup-iters",
        type=int,
        default=3,
    )
    parser.add_argument(
        "--alpha", type=float, default=None, help="Override config's func_alpha[0]"
    )
    parser.add_argument(
        "--single",
        action="store_true",
        help="Save one 1x1 default-size figure per cmax as <out>_cmax<c>.pdf",
    )
    parser.add_argument("--out", type=str, default="plot_ura_diagnostic.pdf")
    args = parser.parse_args()
    cmax_values = [int(v) for v in args.cmax_values.split(",")]

    config = MultiCatConfig.from_yaml(args.config)
    exp = config.experiment
    ba = config.bilevel_asng
    if args.max_iter_lower is not None:
        ba.max_iter_lower = args.max_iter_lower
    dim_cat, dim_con, K = exp.dim_cat, args.cat_k, exp.dim_cont

    matrices = generate_matrices_multicat(
        dim_cat=dim_cat, K=K, dim_con=dim_con, seed=exp.matrix_seed
    )
    alpha = exp.func_alpha[0] if exp.func_alpha else 1
    if args.alpha is not None:
        alpha = args.alpha
    f = partial(
        interaction_type_II_multicat_from_index,
        K=K,
        V_opt_standard=matrices["V_opt_standard"],
        U_opt_standard=matrices["U_opt_standard"],
        b_opt=matrices["b_opt"],
        M=matrices["M"],
        eigenvalues=matrices["eigenvalues_standard"],
        alpha=alpha,
        optimal_x_mapping="affine",
        use_mahalanobis=False,
    )

    opt = BilevelASNG(
        f_upper=f,
        f_lower=None,
        dim_x=dim_cat,
        dim_y=dim_con,
        yb=None,
        flg_y_bounded=False,
        mode=ba.mode,
        true_upper_min=ba.true_upper_min,
        random_seed=args.seed,
        lambda_x=ba.lambda_x,
        lambda_y=ba.lambda_y,
        n_omega=ba.n_omega,
        k_selection_method=ba.k_selection_method,
        cmax=ba.cmax,
        tau_thr=ba.tau_thr,
        max_iter_lower=ba.max_iter_lower,
        Tmin=ba.Tmin,
        Vymin=ba.Vymin,
        Cymax=ba.Cymax,
        restart=ba.restart,
        max_restarts=ba.max_restarts,
        cat_k=K,
    )

    for _ in range(args.warmup_iters):
        x_onehot_w = np.array([opt.upper_asng.sampling() for _ in range(opt.lambda_x)], dtype=int)
        opt.x = onehot_to_binary(x_onehot_w)
        opt.ura()
        opt.upper_iter += 1
        for k in opt.k_min:
            opt.omega_selection_counts[k] += 1
        opt.upper_asng.update(x_onehot_w, opt.f_upper_min)

    # Sample the round to diagnose, exactly as optimize() does.
    x_onehot = np.array([opt.upper_asng.sampling() for _ in range(opt.lambda_x)], dtype=int)
    opt.x = onehot_to_binary(x_onehot)
    unique_x, _ = np.unique(opt.x, axis=0, return_inverse=True)
    n_unique = len(unique_x)
    cat_f_vals = [cat_f_multicat(np.eye(K)[c].flatten(), K) for c in unique_x]
    lambda_y = opt.lambda_y
    print(
        f"warmup_iters={args.warmup_iters}  n_unique={n_unique}  cat_f of sampled candidates={cat_f_vals}"
    )

    baseline_f, f_traj, improve_flags, halt_gen, halt_reason = compute_trajectories(
        opt, unique_x, lambda_y, args.generations, opt.rng
    )
    print(f"halt generation per candidate: {list(halt_gen)}  reasons: {halt_reason}")

    order = np.argsort(cat_f_vals)
    eps = 1e-2
    per_solver_calls = np.arange(args.generations + 1) * lambda_y

    caps = np.minimum(ba.max_iter_lower, np.minimum(args.generations, halt_gen))
    baseline_gen = caps.max()
    baseline_calls = baseline_gen * lambda_y

    if args.single:
        # One default-size figure per cmax, for stepping through back to back.
        # Extra leading frame (cmax=None): curves only, no trigger line.
        cmax_values = [None] + cmax_values
        figs = [plt.subplots() for _ in cmax_values]
        axes = np.array([ax for _, ax in figs])
    else:
        fig, axes = plt.subplots(2, 2, figsize=(5.2, 4.4), sharex=True, sharey=True)

    for ax, cmax in zip(axes.flat, cmax_values):
        if cmax is None:
            for i in order:
                ax.plot(per_solver_calls, np.maximum(f_traj[i], eps), color=PALETTE[i % len(PALETTE)], linewidth=1.4)
            # Same title height as the other frames so the axes don't shift.
            ax.set_title(r"$\phantom{c = 1}$", fontsize=10)
            ax.set_yscale("log")
            ax.grid(True, which="both", alpha=0.3)
            continue
        trigger_gen, trigger_tau, hit_cap = simulate_trigger(
            cmax, ba.tau_thr, ba.max_iter_lower, improve_flags, f_traj, baseline_f, halt_gen
        )
        trigger_calls = trigger_gen * lambda_y

        for i in order:
            color = PALETTE[i % len(PALETTE)]
            vals = np.maximum(f_traj[i], eps)
            ax.plot(per_solver_calls, vals, color=color, linewidth=1.4)

        ax.axvline(trigger_calls, color="0.35", linestyle="--", linewidth=1.2, zorder=0)
        label = "budget reached" if hit_cap else rf"$\tau = {trigger_tau:.2f}$"
        # label = "budget reached" if hit_cap else f"$\\tau = {trigger_tau:.2f} > {ba.tau_thr}$"
        ax.annotate(
            # f"{trigger_calls}, {label}",
            label,
            xy=(trigger_calls, 1),
            xycoords=("data", "axes fraction"),
            xytext=(6, -6),
            textcoords="offset points",
            fontsize=7.5,
            color="0.3",
            va="top",
            ha="left",
            bbox=dict(
                boxstyle="round,pad=0.3",
                facecolor="white",
                edgecolor="0.6",
                alpha=0.85,
                linewidth=0.8,
            ),
        )
        # True optimum of each candidate is cat_f (continuous term reaches 0).
        stop_vals = f_traj[np.arange(n_unique), np.minimum(trigger_gen, caps)]
        tau_true, _ = kendalltau(stop_vals, cat_f_vals)
        c_sym = "c" if args.single else r"c_{\mathrm{max}}"
        ax.set_title(
            rf"${c_sym} = {cmax}$ ($\tau$ vs.\ true ranking $= {tau_true:.2f}$)",
            fontsize=10 if args.single else 8,
        )
        ax.set_yscale("log")
        ax.grid(True, which="both", alpha=0.3)

    for ax in axes.flat:
        ax.set_xlabel("Lower-level FEs")
    if args.single:
        # Identical limits and no tight bbox so every frame lines up exactly.
        xlim = axes[0].get_xlim(), axes[0].get_ylim()
        stem = args.out.removesuffix(".pdf")
        for (fig, ax), cmax in zip(figs, cmax_values):
            ax.set_ylabel(r"Best objective value")
            ax.set_xlim(xlim[0])
            ax.set_ylim(xlim[1])
        # Lay out the plain frame once and pin every frame's axes to that box;
        # per-frame tight_layout shifts the axes depending on the annotation.
        figs[0][0].tight_layout()
        pos = figs[0][1].get_position()
        for (fig, ax), cmax in zip(figs, cmax_values):
            ax.set_position(pos)
            path = f"{stem}_none.pdf" if cmax is None else f"{stem}_cmax{cmax}.pdf"
            fig.savefig(path, dpi=150)
            print(f"Saved: {path}")
    else:
        for ax in axes[:, 0]:
            ax.set_ylabel(r"Best objective value")
        fig.tight_layout(rect=[0, 0, 1, 0.92])
        fig.savefig(args.out, dpi=150, bbox_inches="tight")
        print(f"Saved: {args.out}")
    tau_init, _ = kendalltau(baseline_f, f_traj[np.arange(n_unique), caps])
    print(f"tau_initial_vs_full_budget={tau_init:.3f}")
    print(f"tau_full_budget_vs_true={kendalltau(f_traj[np.arange(n_unique), caps], cat_f_vals)[0]:.3f}")
    print(f"no-early-stop reference for this round: gen={baseline_gen}  calls={baseline_calls}")
    for cmax in [c for c in cmax_values if c is not None]:
        trigger_gen, trigger_tau, hit_cap = simulate_trigger(
            cmax, ba.tau_thr, ba.max_iter_lower, improve_flags, f_traj, baseline_f, halt_gen
        )
        unused = baseline_calls - trigger_gen * lambda_y
        final_vals = f_traj[np.arange(n_unique), caps]
        stop_vals = f_traj[np.arange(n_unique), np.minimum(trigger_gen, caps)]
        tau_final, _ = kendalltau(stop_vals, final_vals)
        same_best = np.argmin(stop_vals) == np.argmin(final_vals)
        # True optimum of each candidate is cat_f (continuous term reaches 0).
        tau_true, _ = kendalltau(stop_vals, cat_f_vals)
        print(
            f"cmax={cmax:3d}  trigger_gen={trigger_gen:3d}  per-solver calls={trigger_gen * lambda_y:5d}  "
            f"tau={trigger_tau:.3f}  hit_budget_cap={hit_cap}  unused_vs_baseline={unused:5d}  "
            f"tau_vs_full_budget={tau_final:.3f}  same_best={same_best}  "
            f"tau_vs_true={tau_true:.3f}"
        )


if __name__ == "__main__":
    main()
