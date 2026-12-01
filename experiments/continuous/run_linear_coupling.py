import argparse
import inspect
import os

import numpy as np
import pandas as pd
import torch

from ura.bilevel_cma import BilevelCMA, BilevelCMAGrad, BilevelCMALBFGS, MyDdCma, mirror
from ura.common import SAFEGUARD_PRESETS
from ura.fidelity_oracles import qcoupling_oracle

DIM_X = 10
DIM_Y_LIST = [10, 30, 100, 300, 1000]
# Base-10 exponents of the inner condition number kappa(A) that can be run
# (--cond-exps); DEFAULT_COND_EXPS is the original kappa in {1, 1e4} sweep.
COND_EXPS = [0, 1, 2, 3, 4]
DEFAULT_COND_EXPS = [0, 4]
N_TRIALS = 20
BOUND = 5.0

GAP_TOL = 1e-6
VXMIN = 1e-8
CXMAX = 1e6

DATA_DIR = os.environ.get("URA_DATA_DIR", "results_data")
os.makedirs(DATA_DIR, exist_ok=True)


def make_quadratic_coupling(
    condition: float,
    dim_y: int,
    C_mat: np.ndarray,
    R_inner: np.ndarray,
):
    """
    f(x, y) = 1/2 ||x||^2 + 1/2 (y - Cx)^T A (y - Cx)
    where A = R^T diag(w) R with w logspaced from 1 to condition.

    Inner Hessian w.r.t. y = A, condition number = condition.
    Lower-level optimum: y*(x) = Cx.
    After substitution: f(x, y*(x)) = 1/2 ||x||^2, minimised at x*=0, y*=0.
    """
    w = np.logspace(0, np.log10(condition), dim_y)

    def _Av(r):
        return R_inner.T @ (w * (R_inner @ r))

    def f_upper(x, y):
        r = y - C_mat @ x
        return 0.5 * np.dot(x, x) + 0.5 * np.dot(r, _Av(r))

    def f_batch(Z):
        """Vectorized f_upper for a population Z of shape (lam, N)."""
        X = Z[:, :DIM_X]
        R = Z[:, DIM_X:] - X @ C_mat.T
        AR = ((R @ R_inner.T) * w) @ R_inner
        return 0.5 * np.sum(X**2, axis=1) + 0.5 * np.sum(R * AR, axis=1)

    def df_lower(x, y):
        return _Av(y - C_mat @ x)

    def df_full(x, y):
        Ar = _Av(y - C_mat @ x)
        return np.concatenate([x - C_mat.T @ Ar, Ar])

    return f_upper, f_batch, df_lower, df_full


ABLATION_MODES = ("full", "no-es", "no-ws", "no-es-no-ws")

# kendalltau is bounded in [-1, 1], so tau_thr > 1 makes BilevelCMALBFGS's
# `while tau <= self.tau_thr` rank-stability check never trigger -- disabling
# that early stop needs no code change, just this constructor kwarg.
NO_ES_TAU_THR = 2.0

_ABLATION_LBFGS_KWARGS = {
    "full":        {"restart": True},
    "no-es":       {"tau_thr": NO_ES_TAU_THR, "restart": True},
    "no-ws":       {"warm_start": False, "restart": True},
    "no-es-no-ws": {"tau_thr": NO_ES_TAU_THR, "warm_start": False, "restart": True},
}
ABLATION_LBFGS_LABEL = {
    "full":        "URA-L-BFGS",
    "no-es":       "URA-L-BFGS (no-es)",
    "no-ws":       "URA-L-BFGS (no-ws)",
    "no-es-no-ws": "URA-L-BFGS (no-es-no-ws)",
}


def build_configs(ablation: str = "full") -> list[dict]:
    """Method configs for the `configs` loop in run_single_trial.

    `ablation` selects the URA-L-BFGS variant (one of ABLATION_MODES):
    "full" is the normal solver; "no-es" disables the rank-stability early
    stop via tau_thr (see NO_ES_TAU_THR); "no-ws" disables warm-starting
    (BilevelCMALBFGS's warm_start=False); "no-es-no-ws" combines both. Each
    non-"full" variant gets its own label so its output never collides with
    the normal run or with another ablation mode. All four modes also turn
    on CMA-ES restarts (restart=True, overriding run_single_trial's
    common_kwargs restart=False).
    """
    if ablation not in _ABLATION_LBFGS_KWARGS:
        raise ValueError(f"ablation must be one of {ABLATION_MODES}, got {ablation!r}")
    return [
        {"label": "URA-GD", "cls": BilevelCMAGrad, "extra": {"use_rmsprop": False}},
        {"label": "URA-RMSprop", "cls": BilevelCMAGrad, "extra": {"use_rmsprop": True}},
        {
            "label": ABLATION_LBFGS_LABEL[ablation],
            "cls": BilevelCMALBFGS,
            "extra": _ABLATION_LBFGS_KWARGS[ablation],
            "cmax": None,
        },
        {"label": "URA-CMA-ES", "cls": BilevelCMA, "extra": {}},
    ]


# Alternating baseline: one CMA-ES generation over x (with y frozen), then N
# L-BFGS iterations over y (with x frozen at the CMA-ES mean), repeated.
ALT_N_LIST = [1, 10, 100, 1000]
ALT_LABELS = {N: f"Alt-CMA-LBFGS (N={N})" for N in ALT_N_LIST}
# Stagnation window for the alternating baseline's restarts; matches the
# gap_window_size_x passed to the URA solvers below.
ALT_GAP_WINDOW = 60

BASELINE_METHODS = ["CMA-ES (black-box)", "L-BFGS (white-box)", *ALT_LABELS.values()]



def all_methods(ablation: str = "full") -> list[str]:
    return [cfg["label"] for cfg in build_configs(ablation)] + BASELINE_METHODS


# Default (full, non-ablation) method universe, used as run_single_trial's fallback.
ALL_METHODS = all_methods()


def save_csv(trial_traces: dict, dim_x: int, dim_y: int, trial_idx: int) -> None:
    """Save one trial's traces. Filename carries the trial index so that
    parallel invocations (one per trial, launched from the shell script)
    never write the same path."""
    for prob_label, method_dict in trial_traces.items():
        for method, traces in method_dict.items():
            iters, total_calls, fvals, upper_calls, lower_calls, grad_calls = traces
            df = pd.DataFrame(
                {
                    "trial": trial_idx,
                    "iteration": iters,
                    "upper_calls": upper_calls,
                    "lower_calls": lower_calls,
                    "total_calls": total_calls,
                    "grad_calls": grad_calls,
                    "f_upper_min": fvals,
                }
            )
            safe_method = method.replace(" ", "_").replace("(", "").replace(")", "")
            path = os.path.join(
                DATA_DIR,
                f"x{dim_x}_y{dim_y}_{prob_label}_{safe_method}_trial{trial_idx:02d}.csv",
            )
            df.to_csv(path, index=False)
            print(f"saved {path}")


def run_alternating_baseline(
    trial_idx: int,
    dim_y: int,
    n_lbfgs: int,
    f_upper,
    f_batch,
    df_lower,
    restart: bool = True,
) -> tuple:
    """Alternate one CMA-ES generation over x (y frozen) with `n_lbfgs` L-BFGS
    iterations over y (x frozen at the mirrored CMA-ES mean).

    Unlike URA, every x candidate in a generation is ranked against the same
    shared y rather than its own inner solution. The torch L-BFGS optimizer
    persists across alternations, so its curvature history is warm-started
    (the inner Hessian A does not depend on x).

    `restart` mirrors URA's restart=True: on stagnation (per-generation best f
    flat within GAP_TOL over ALT_GAP_WINDOW generations), an ill-conditioned
    or a collapsed CMA-ES, restart from the same initial x mean with a fresh
    CMA-ES seed, a fresh random y and a fresh L-BFGS state, until success or
    the budget runs out. The logged f is the best seen across all restarts.
    """
    rng = np.random.default_rng(trial_idx)
    x_mean0 = rng.random(DIM_X) * (2 * BOUND) - BOUND
    y = rng.random(dim_y) * (2 * BOUND) - BOUND
    xlo, xhi = np.full(DIM_X, -BOUND), np.full(DIM_X, BOUND)

    def new_cma(seed):
        return MyDdCma(
            x_mean0,
            np.full(DIM_X, BOUND / 2),
            flg_variance_update=True,
            beta_eig=10 * DIM_X**2,
            random_seed=seed,
        )

    def new_lbfgs(y0):
        param = torch.nn.Parameter(torch.tensor(y0.copy(), dtype=torch.float64))
        # Same hyperparameters as URA-L-BFGS's inner solver, with max_iter=N.
        # torch's default max_eval (max_iter * 5 // 4) is shared with the line
        # search, so with small N it starves strong-Wolfe (N=1 gives it zero
        # evals, so t=0 and y never moves); budget a full line search per iteration.
        optimizer = torch.optim.LBFGS(
            [param],
            lr=1.0,
            history_size=10,
            line_search_fn="strong_wolfe",
            max_iter=n_lbfgs,
            max_eval=25 * n_lbfgs,
        )
        return param, optimizer

    cma = new_cma(trial_idx)
    param, optimizer = new_lbfgs(y)
    x_fixed = x_mean0
    upper_calls = 0
    lower_calls = 0
    f_gen = np.inf  # best f within the current generation
    f_best = float(f_upper(x_mean0, y))

    def closure():
        nonlocal lower_calls, f_gen
        optimizer.zero_grad()
        y_np = np.clip(param.detach().numpy(), -BOUND, BOUND)
        f_val = float(f_upper(x_fixed, y_np))
        param.grad = torch.tensor(df_lower(x_fixed, y_np), dtype=torch.float64)
        lower_calls += 1
        f_gen = min(f_gen, f_val)
        return torch.tensor(f_val, dtype=torch.float64)

    iter_trace: list[int] = [0]
    upper_trace: list[int] = [0]
    lower_trace: list[int] = [0]
    fval_trace: list[float] = [f_best]
    f_gen_hist: list[float] = []

    step = 0
    while upper_calls + lower_calls < 10**6:
        # CMA-ES generation over x, ranked against the current shared y.
        arx, ary, arz = cma.sample()
        arx_m = mirror(arx, xlo, xhi)
        Z = np.hstack([arx_m, np.broadcast_to(y, (len(arx_m), dim_y))])
        fvals = f_batch(Z)
        upper_calls += len(fvals)
        f_gen = float(fvals.min())

        cma.update(np.argsort(fvals), arx, ary, arz)
        cma.t += 1  # onestep() is bypassed; see the CMA-ES (black-box) baseline
        log_det_D = np.sum(np.log(cma.D))
        cma.D /= np.exp(log_det_D / len(cma.D))
        cma.sigma *= np.exp(log_det_D / len(cma.D))
        cma.D = np.minimum(cma.D, (2 * BOUND) / 4 / cma.sigma)

        # N L-BFGS iterations over y, with x frozen at the new CMA-ES mean.
        x_fixed = mirror(cma.xmean, xlo, xhi)
        optimizer.step(closure)
        y = np.clip(param.detach().numpy(), -BOUND, BOUND).copy()

        f_best = min(f_best, f_gen)
        f_gen_hist.append(f_gen)
        step += 1
        iter_trace.append(step)
        upper_trace.append(upper_calls)
        lower_trace.append(lower_calls)
        fval_trace.append(f_best)

        if f_best < GAP_TOL:
            break
        stagnated = (
            len(f_gen_hist) > ALT_GAP_WINDOW
            and np.ptp(f_gen_hist[-ALT_GAP_WINDOW:]) <= GAP_TOL
        )
        if (
            stagnated
            or cma.S.max() / cma.S.min() > CXMAX
            or cma.coordinate_std.max() < VXMIN
        ):
            if not restart:
                break
            cma = new_cma(rng.integers(999999))
            y = rng.random(dim_y) * (2 * BOUND) - BOUND
            param, optimizer = new_lbfgs(y)
            f_gen_hist = []

    upper_arr = np.array(upper_trace)
    lower_arr = np.array(lower_trace)
    return (
        np.array(iter_trace),
        upper_arr + lower_arr,
        np.array(fval_trace),
        upper_arr,
        lower_arr,
        # closure() computes f and its gradient together every call.
        lower_arr.copy(),
    )


def cond_label(cond_exp: int) -> str:
    """Problem-label suffix for kappa(A) = 10**cond_exp. Exponents 0 and 4
    keep the "cond1"/"cond1e4" labels the original 2-condition sweep used, so
    their result files stay compatible."""
    return "cond1" if cond_exp == 0 else f"cond1e{cond_exp}"


def run_single_trial(
    trial_idx: int,
    dim_y: int,
    C_mat: np.ndarray,
    R_inner: np.ndarray,
    methods: list[str] | None = None,
    ablation: str = "full",
    zero_coupling: bool = False,
    cond_exps: list[int] = DEFAULT_COND_EXPS,
    fidelity: bool = False,
    safeguard: str = "none",
    max_iter_lower: int | None = None,
) -> dict:
    """Run the selected methods for one trial. Returns {prob_label: {method: traces}}.

    `methods` restricts which of all_methods(ablation) are run; None (the
    default) runs all of them. `ablation` selects the URA-L-BFGS variant, one
    of ABLATION_MODES (see build_configs). `zero_coupling` zeroes out C_mat
    (the matrix multiplying x in y - Cx), decoupling the lower-level optimum
    y*(x)=0 from x entirely; problems are labeled "qdecoupled_*" instead of
    "qcoupling_*" so the two never collide. Combined with the two condition
    numbers below, coupled/decoupled x {cond=1, cond=1e4} gives 4 total
    benchmark function types.
    """
    configs = build_configs(ablation)
    if methods is None:
        methods = all_methods(ablation)
    methods = set(methods)

    n = DIM_X + dim_y
    xb = np.array([[-BOUND] * DIM_X, [BOUND] * DIM_X])
    yb = np.array([[-BOUND] * dim_y, [BOUND] * dim_y])
    full_bounds = np.array([[-BOUND] * n, [BOUND] * n])

    # Zeroing C_mat post-hoc (rather than skipping its construction in
    # __main__) keeps the RNG stream -- and so R_inner and every other random
    # draw -- identical between coupled and decoupled runs.
    C_eff = np.zeros_like(C_mat) if zero_coupling else C_mat
    label_prefix = "qdecoupled" if zero_coupling else "qcoupling"

    problems = [
        (
            f"{label_prefix}_{cond_label(e)}",
            *make_quadratic_coupling(10.0**e, dim_y, C_eff, R_inner),
        )
        for e in cond_exps
    ]

    trial_traces: dict[str, dict[str, tuple]] = {pl: {} for pl, *_ in problems}

    for prob_label, f_upper, _, df_lower, __ in problems:
        for cfg in configs:
            if cfg["label"] not in methods:
                continue
            if safeguard != "none":
                # Early-stopping safeguard preset: own label so outputs never collide.
                cfg = {**cfg, "label": f"{cfg['label']} sg-{safeguard}",
                       "extra": {**cfg["extra"], **SAFEGUARD_PRESETS[safeguard]}}
            # BilevelCMA (fully black-box) has no single_objective flag; passing
            # f_lower=f_upper directly reproduces the same "minimize, don't play
            # minimax" semantics that single_objective=True gives the other solvers.
            common_kwargs = dict(
                f_upper=f_upper,
                f_lower=f_upper if cfg["cls"] is BilevelCMA else None,
                dim_x=DIM_X,
                dim_y=dim_y,
                xb=xb,
                yb=yb,
                df_lower=df_lower,
                single_objective=True,
                variance_update_x=True,
                true_upper_min=0.0,
                random_seed=trial_idx,
                cmax=20,
                max_iter=10**18,
                max_f_calls=10**6,
                n_omega=1,
                restart=True,
                gap_window_size_x=60,
            )
            kwargs = {**common_kwargs, **cfg["extra"]}
            if max_iter_lower is not None:
                kwargs["max_iter_lower"] = max_iter_lower
            if fidelity:
                kwargs["fidelity_oracle"] = qcoupling_oracle(f_upper, df_lower, C_eff, yb)
            if "cmax" in cfg:
                kwargs["cmax"] = cfg["cmax"]
            # Drop kwargs the target class's constructor doesn't accept (e.g.
            # BilevelCMA has no df_lower/single_objective).
            accepted = set(inspect.signature(cfg["cls"].__init__).parameters)
            kwargs = {k: v for k, v in kwargs.items() if k in accepted}
            solver = cfg["cls"](**kwargs)
            x0 = mirror(solver.x_mean, xb[0], xb[1])
            f0 = solver.f_upper(x0, solver.y[0])

            _, _, _, _, _, _, log_df = solver.optimize()
            if fidelity:
                fid_cols = [c for c in log_df.columns if c.startswith("fid_")]
                fid_df = log_df[["upper_call_count", "lower_call_count", *fid_cols]].copy()
                fid_df.insert(0, "iteration", np.arange(1, len(log_df) + 1))
                fid_df.insert(0, "trial", trial_idx)
                safe = cfg["label"].replace(" ", "_").replace("(", "").replace(")", "")
                fid_df.to_csv(
                    os.path.join(
                        DATA_DIR,
                        f"x{DIM_X}_y{dim_y}_{prob_label}_{safe}_fidelity_trial{trial_idx:02d}.csv",
                    ),
                    index=False,
                )

            iters = np.arange(len(log_df) + 1)
            upper_calls = np.concatenate([[0], log_df["upper_call_count"].to_numpy()])
            lower_calls = np.concatenate([[0], log_df["lower_call_count"].to_numpy()])
            total_calls = upper_calls + lower_calls
            fvals = np.concatenate([[f0], log_df["f_upper_min"].to_numpy()])
            # BilevelCMA (fully black-box) never calls df_lower, so it has no
            # grad_call_count column; treat that as zero gradient calls.
            if "grad_call_count" in log_df.columns:
                grad_calls = np.concatenate(
                    [[0], log_df["grad_call_count"].to_numpy()]
                )
            else:
                grad_calls = np.zeros_like(total_calls)
            trial_traces[prob_label][cfg["label"]] = (
                iters,
                total_calls,
                fvals,
                upper_calls,
                lower_calls,
                grad_calls,
            )

    for prob_label, f_upper_prob, f_batch_prob, _, __ in problems:
        if "CMA-ES (black-box)" not in methods:
            continue
        rng_cma = np.random.default_rng(trial_idx)
        f_calls = 0
        f_best = np.inf
        z_best = None
        step = 0

        mean0 = rng_cma.random(n) * (2 * BOUND) - BOUND
        D0 = np.full(n, BOUND / 2)
        cma = MyDdCma(
            mean0,
            D0,
            flg_variance_update=True,
            beta_eig=10 * n,
            random_seed=trial_idx,
        )

        f_init_cma = float(f_batch_prob(mean0.reshape(1, -1))[0])
        calls_trace: list[int] = [0]
        fcalls_trace: list[int] = [0]
        fval_trace: list[float] = [f_init_cma]

        while f_calls < 10**6:
            arx, ary, arz = cma.sample()
            arx_m = mirror(arx, full_bounds[0], full_bounds[1])
            fvals_cma = f_batch_prob(arx_m)
            f_calls += len(fvals_cma)

            idx_b = int(np.argmin(fvals_cma))
            if fvals_cma[idx_b] < f_best:
                f_best = float(fvals_cma[idx_b])
                z_best = arx_m[idx_b].copy()

            cma.update(np.argsort(fvals_cma), arx, ary, arz)
            # ddcma.py only advances .t inside onestep(), which we bypass here;
            # advance it ourselves so the lazy-eigendecomposition schedule (teig,
            # set from beta_eig at construction) actually engages.
            cma.t += 1

            log_det_D = np.sum(np.log(cma.D))
            cma.D /= np.exp(log_det_D / len(cma.D))
            cma.sigma *= np.exp(log_det_D / len(cma.D))
            cma.D = np.minimum(cma.D, (2 * BOUND) / 4 / cma.sigma)

            step += 1
            calls_trace.append(step)
            fcalls_trace.append(f_calls)
            fval_trace.append(f_best)

            if f_best < GAP_TOL:
                break
            if cma.S.max() / cma.S.min() > CXMAX:
                break
            if cma.coordinate_std.max() < VXMIN:
                break

        iters_arr = np.array(calls_trace)
        fcalls_arr = np.array(fcalls_trace)
        fval_arr = np.array(fval_trace)
        trial_traces[prob_label]["CMA-ES (black-box)"] = (
            iters_arr,
            fcalls_arr,
            fval_arr,
            np.zeros_like(iters_arr),
            fcalls_arr,
            np.zeros_like(iters_arr),  # black-box: no gradient calls
        )

    for prob_label, f_upper_prob, _, __, df_full_prob in problems:
        if "L-BFGS (white-box)" not in methods:
            continue
        z_init = np.random.default_rng(trial_idx).uniform(-BOUND, BOUND, size=n)

        param = torch.nn.Parameter(torch.tensor(z_init.copy(), dtype=torch.float64))
        # Same hyperparameters as URA-L-BFGS's inner solver (see BilevelCMALBFGS
        # defaults) so the full-space baseline is a fair comparison.
        optimizer = torch.optim.LBFGS(
            [param],
            lr=1.0,
            history_size=10,
            line_search_fn="strong_wolfe",
            max_iter=20,
        )

        fcall_counter = [0]
        last_f = [float("inf")]
        last_g = [None]

        def closure():
            optimizer.zero_grad()
            z_np = param.detach().numpy().copy()
            f_val = float(f_upper_prob(z_np[:DIM_X], z_np[DIM_X:]))
            g_val = df_full_prob(z_np[:DIM_X], z_np[DIM_X:])
            param.grad = torch.tensor(g_val.copy(), dtype=torch.float64)
            fcall_counter[0] += 1
            last_f[0] = f_val
            last_g[0] = g_val
            return torch.tensor(f_val, dtype=torch.float64)

        iter_trace: list[int] = [0]
        fcalls_trace_bfgs: list[int] = [0]
        fval_trace_bfgs: list[float] = [f_upper_prob(z_init[:DIM_X], z_init[DIM_X:])]

        for step_idx in range(1, 10**4 + 1):
            optimizer.step(closure)
            iter_trace.append(step_idx)
            fcalls_trace_bfgs.append(fcall_counter[0])
            fval_trace_bfgs.append(last_f[0])
            # Same convergence target as the CMA-ES baseline.
            if last_f[0] < GAP_TOL:
                break

        iters_arr = np.array(iter_trace)
        fcalls_arr = np.array(fcalls_trace_bfgs)
        fval_arr = np.array(fval_trace_bfgs)
        trial_traces[prob_label]["L-BFGS (white-box)"] = (
            iters_arr,
            fcalls_arr,
            fval_arr,
            fcalls_arr,
            np.zeros_like(iters_arr),
            # closure() computes f and its gradient together every call, so
            # gradient calls equal function calls here.
            fcalls_arr,
        )

    for prob_label, f_upper_prob, f_batch_prob, df_lower_prob, _ in problems:
        for n_lbfgs, alt_label in ALT_LABELS.items():
            if alt_label not in methods:
                continue
            trial_traces[prob_label][alt_label] = run_alternating_baseline(
                trial_idx, dim_y, n_lbfgs, f_upper_prob, f_batch_prob, df_lower_prob
            )

    print(f"  [trial {trial_idx:2d} | dim_y={dim_y}] done", flush=True)
    return trial_traces


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run one trial (all methods) for one dim_y. "
        "Launch multiple copies (see run_linear_coupling.sh) to parallelize "
        "across trials/dim_y instead of parallelizing inside this script."
    )
    parser.add_argument("--dim-y", type=int, required=True, choices=DIM_Y_LIST)
    parser.add_argument("--trial", type=int, required=True)
    parser.add_argument(
        "--methods",
        type=str,
        default=None,
        help=(
            "Comma-separated subset of methods to run (default: all). Choices "
            "depend on --ablation, e.g. with --ablation=no-es: "
            f"{', '.join(all_methods('no-es'))}."
        ),
    )
    parser.add_argument(
        "--ablation",
        type=str,
        default="full",
        choices=ABLATION_MODES,
        help=(
            "Which URA-L-BFGS variant to run (default: full, i.e. normal "
            "URA-L-BFGS): 'no-es' disables the rank-stability early stop "
            "(tau_thr set > 1), 'no-ws' disables warm-starting (curvature "
            "state no longer persists across outer CMA-ES generations), "
            "'no-es-no-ws' combines both. Each non-'full' mode gets its own "
            "label (e.g. 'URA-L-BFGS (no-es)') so its output never collides "
            "with the normal run or another ablation mode."
        ),
    )
    parser.add_argument(
        "--zero-coupling",
        action="store_true",
        help=(
            "Zero out C_mat (the matrix multiplying x in y - Cx), decoupling "
            "the lower-level optimum from x entirely. Problems are then "
            "labeled 'qdecoupled_cond1'/'qdecoupled_cond1e4' instead of "
            "'qcoupling_cond1'/'qcoupling_cond1e4', so running once with and "
            "once without this flag gives 4 total benchmark function types "
            "(coupled/decoupled x the two condition numbers) without collision."
        ),
    )
    parser.add_argument(
        "--fidelity",
        action="store_true",
        help="Also log ranking fidelity vs. the exact lower-level optimum to "
        "results_data/*_fidelity_trialNN.csv (not counted as function evaluations).",
    )
    parser.add_argument(
        "--max-iter-lower",
        type=int,
        default=None,
        help="Override the solvers' max_iter_lower (class default 50).",
    )
    parser.add_argument(
        "--safeguard",
        default="none",
        choices=list(SAFEGUARD_PRESETS),
        help="Early-stopping safeguard preset (ura.common.SAFEGUARD_PRESETS) applied to "
        "the selected URA methods; their labels get a ' sg-<name>' suffix.",
    )
    parser.add_argument(
        "--cond-exps",
        type=str,
        default=",".join(map(str, DEFAULT_COND_EXPS)),
        help="Comma-separated base-10 exponents of kappa(A), a subset of "
        f"{COND_EXPS} (default: {','.join(map(str, DEFAULT_COND_EXPS))}).",
    )
    args = parser.parse_args()
    try:
        args.cond_exps = [int(e) for e in args.cond_exps.split(",") if e.strip()]
    except ValueError:
        parser.error(f"--cond-exps must be comma-separated integers, got {args.cond_exps!r}")
    bad = [e for e in args.cond_exps if e not in COND_EXPS]
    if bad or not args.cond_exps:
        parser.error(f"--cond-exps must be a non-empty subset of {COND_EXPS}")
    return args


if __name__ == "__main__":
    args = parse_args()
    DIM_Y = args.dim_y
    trial_idx = args.trial
    methods_universe = all_methods(args.ablation)

    if args.methods is None:
        methods = methods_universe
    else:
        methods = [m.strip() for m in args.methods.split(",") if m.strip()]
        unknown = [m for m in methods if m not in methods_universe]
        if unknown:
            raise SystemExit(
                f"Unknown method(s) {unknown}; choices are {methods_universe}"
            )

    print(
        f"[dim_y={DIM_Y} trial={trial_idx}] starting "
        f"(methods={methods}, ablation={args.ablation}, "
        f"zero_coupling={args.zero_coupling}, cond_exps={args.cond_exps})"
    )

    # Fixed randomness: objective function geometry (depends only on DIM_Y,
    # so every trial/process for a given DIM_Y reconstructs the same problem).
    rng = np.random.default_rng(42)
    _Q_C, _ = np.linalg.qr(rng.standard_normal((DIM_Y, DIM_X)))
    C_mat = _Q_C

    _Q_R, _R_R = np.linalg.qr(rng.standard_normal((DIM_Y, DIM_Y)))
    R_inner = _Q_R * np.sign(np.diag(_R_R))

    trial_traces = run_single_trial(
        trial_idx,
        DIM_Y,
        C_mat,
        R_inner,
        methods=methods,
        ablation=args.ablation,
        zero_coupling=args.zero_coupling,
        cond_exps=args.cond_exps,
        fidelity=args.fidelity,
        safeguard=args.safeguard,
        max_iter_lower=args.max_iter_lower,
    )
    save_csv(trial_traces, DIM_X, DIM_Y, trial_idx)
