"""Multi-category experiment runner for BilevelASNG and CatCMA.

Each categorical variable has K >= 2 possible values (K=2 reduces to the binary case).

CatCMA path:
  - c from catcma.ask() is a one-hot matrix (n_ca, K); passed as c.flatten() to the function.
  - Optimal: every variable at category 0 (cat_f = 0).
  - All four modes are supported: "cat", "ws", "hr", "icat".
  - For "hr" / "icat" (is_proposed=True): the continuous variable encodes a matrix V_param of
    shape (n_co, n_ca*K) and bias b_param of shape (n_co), so cont_dim = n_co*(n_ca*K+1).
    proposed_method(c_flat, x_param) recovers the actual x = V_param @ c_flat + b_param.

BilevelASNG path:
  - ASNG produces category index vectors (argmax of one-hot), shape (n_ca,) with int values
    in {0, ..., K-1}.
  - A wrapper converts indices to flattened one-hot before calling the objective.
  - Optimal: every variable at category index 0.
  - The per-variable theta logged to CSV is theta[:, 1] (probability of category 1), which
    is only a partial picture for K > 2; all K thetas would require changing the log schema.
"""

import argparse
import os
from collections import deque
from datetime import datetime
from functools import partial

import numpy as np
from config_multi import MultiCatConfig

from ura.benchmarks.mixed_categorical_multi import (
    generate_matrices_multicat,
    interaction_type_II_multicat,
    interaction_type_II_multicat_from_index,
)
from ura.common import SAFEGUARD_PRESETS
from ura.fidelity_oracles import multicat_type_ii_oracle


def get_output_dir_base(config_path: str) -> str:
    config_name = os.path.splitext(os.path.basename(config_path))[0]
    timestamp = datetime.now().strftime("%y%m%d_%H%M%S")
    return f"out/{config_name}_{timestamp}"


# ---------------------------------------------------------------------------
# CatCMA runner
# ---------------------------------------------------------------------------


def run_catcma_multicat_experiment(
    fn_name: str,
    func,
    dim_x: int,
    K: int,
    dim_y: int,
    output_dir: str,
    func_kwargs: dict,
    config: MultiCatConfig,
) -> None:
    from ura.catcma import CatCMA

    os.makedirs(output_dir, exist_ok=True)

    seed = config.experiment.seed
    config.to_yaml(f"{output_dir}/cat_{dim_x}_K{K}_cont_{dim_y}_seed_{seed}_config.yaml")

    cc = config.catcma
    is_proposed = cc.is_proposed

    cat_num = K * np.ones(dim_x, dtype=np.int64)
    # For is_proposed, x encodes V_param (n_co x n_ca*K) and b_param (n_co)
    cont_dim = dim_y * (dim_x * K + 1) if is_proposed else dim_y

    rng = np.random.default_rng(seed)

    optimizer = CatCMA(
        mean=np.zeros(cont_dim),
        sigma=1.0 / (cont_dim + dim_x * K),
        cat_num=cat_num,
        seed=seed,
    )

    f = partial(func, **func_kwargs, is_proposed=is_proposed)

    log_path = f"{output_dir}/cat_{dim_x}_K{K}_cont_{dim_y}_seed_{seed}_log.csv"
    with open(log_path, "w") as file:
        file.write("generation,f_eval,f_value,restart\n")

    min_fval = np.inf
    total_f_eval = 0
    restart_count = 0
    num_gen = 10**100

    while total_f_eval < cc.max_f_eval:
        fval_hist = deque(maxlen=cc.gap_window_size)
        is_warmstart = cc.flg_warmstart
        flg_categorical_update = not is_warmstart
        f_freeze = cc.t_freeze_scale * 1e2 * cont_dim / optimizer.population_size
        should_restart = False

        for generation in range(num_gen):
            solutions = []
            min_genf = np.inf

            if generation >= f_freeze:
                is_warmstart = False
                flg_categorical_update = True
            else:
                c_warmstart = None

            for _ in range(optimizer.population_size):
                x, c = optimizer.ask()
                c_flat = c.flatten()

                if is_warmstart:
                    if c_warmstart is None:
                        c_warmstart = c
                    c_flat = c_warmstart.flatten()

                value = f(c_flat, x)
                min_genf = min(value, min_genf)
                min_fval = min(value, min_fval)
                solutions.append(((x, c), value))

            total_f_eval += optimizer.population_size
            optimizer.tell(solutions, flg_categorical_update=flg_categorical_update)

            with open(log_path, "a") as file:
                file.write(f"{generation},{total_f_eval},{min_genf},{restart_count}\n")

            if flg_categorical_update:
                fval_hist.append(min_genf)

            if np.abs(min_fval - cc.true_upper_min) < cc.gap_tolerance:
                break
            if total_f_eval >= cc.max_f_eval:
                break
            if optimizer.should_stop():
                should_restart = True
                break
            if flg_categorical_update and len(fval_hist) >= cc.gap_window_size:
                if np.ptp(fval_hist) < cc.gap_tolerance:
                    should_restart = True
                    break

        if (
            should_restart
            and cc.restart
            and total_f_eval < cc.max_f_eval
            and restart_count < cc.max_restarts
        ):
            restart_count += 1
            optimizer = CatCMA(
                mean=np.zeros(cont_dim),
                sigma=1.0 / (cont_dim + dim_x * K),
                cat_num=cat_num,
                seed=rng.integers(999999),
            )
        else:
            break

    with open(
        f"{output_dir}/cat_{dim_x}_K{K}_cont_{dim_y}_seed_{seed}_final.csv", "w"
    ) as file:
        file.write("f_acc,f_eval,n_restarts\n")
        file.write(
            f"{np.abs(min_fval - cc.true_upper_min)},{total_f_eval},{restart_count}\n"
        )


# ---------------------------------------------------------------------------
# BilevelASNG runner
# ---------------------------------------------------------------------------


def run_asng_multicat_experiment(
    fn_name: str,
    func,
    dim_x: int,
    K: int,
    dim_y: int,
    output_dir: str,
    func_kwargs: dict,
    config: MultiCatConfig,
    fidelity: bool = False,
    fidelity_oracle=None,
) -> None:
    from ura.bilevel_asng import BilevelASNG

    os.makedirs(output_dir, exist_ok=True)

    seed = config.experiment.seed
    config.to_yaml(f"{output_dir}/cat_{dim_x}_K{K}_cont_{dim_y}_seed_{seed}_config.yaml")

    ba = config.bilevel_asng
    n_omega = ba.n_omega if ba.n_omega is not None else 3 * ba.lambda_x
    gap_window_size_x = 50 if ba.restart else ba.gap_window_size_x

    f = partial(func, **func_kwargs)

    optimizer = BilevelASNG(
        f_upper=f,
        f_lower=None,
        dim_x=dim_x,
        dim_y=dim_y,
        yb=None,
        flg_y_bounded=False,
        mode=ba.mode,
        true_upper_min=ba.true_upper_min,
        random_seed=seed,
        lambda_x=ba.lambda_x,
        lambda_y=ba.lambda_y,
        n_omega=n_omega,
        k_selection_method=ba.k_selection_method,
        boltzmann_betamax=ba.boltzmann_betamax,
        boltzmann_tmax=ba.boltzmann_tmax,
        alpha=ba.alpha,
        delta_init=ba.delta_init,
        Delta_max=ba.Delta_max,
        Vymin=ba.Vymin,
        Cymax=ba.Cymax,
        Tmin=ba.Tmin,
        cmax=ba.cmax,
        tau_thr=ba.tau_thr,
        pn=ba.pn,
        pp=ba.pp,
        p_thr=ba.p_thr,
        gap_tolerance_x=ba.gap_tolerance_x,
        gap_tolerance_y=ba.gap_tolerance_y,
        gap_window_size_x=gap_window_size_x,
        gap_window_size_y=ba.gap_window_size_y,
        max_f_calls=ba.max_f_calls,
        max_iter=ba.max_iter,
        max_iter_lower=ba.max_iter_lower,
        restart=ba.restart,
        max_restarts=ba.max_restarts,
        reset_all=ba.reset_all,
        cat_k=K,
        fidelity_oracle=(
            fidelity_oracle if fidelity_oracle is not None
            else multicat_type_ii_oracle(K) if fidelity else None
        ),
        min_lower_progress=ba.min_lower_progress,
        refine_top=ba.refine_top,
        refine_every=ba.refine_every,
    )

    tb_log_level = config.experiment.tb_log_level
    log_path = f"{output_dir}/cat_{dim_x}_K{K}_cont_{dim_y}_seed_{seed}_log.csv"

    f_upper_min, f_lower_min, f_upper_calls, f_lower_calls, x_min, y_min = optimizer.optimize(
        log_file_path=log_path,
        tensorboard_log_dir=(
            f"{output_dir}/cat_{dim_x}_K{K}_cont_{dim_y}_seed_{seed}_tensorboard"
            if tb_log_level
            else None
        ),
        tb_log_level=tb_log_level or "upper",
    )

    with open(
        f"{output_dir}/cat_{dim_x}_K{K}_cont_{dim_y}_seed_{seed}_final.csv", "w"
    ) as file:
        file.write("f_acc,f_eval,f_upper_eval,f_lower_eval,n_restarts\n")
        file.write(
            f"{np.abs(f_upper_min)},{optimizer.f_total_calls},"
            f"{f_upper_calls},{f_lower_calls},{optimizer.n_restarts}\n"
        )


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------


def run_experiment(
    fn_name: str,
    func,
    dim_x: int,
    K: int,
    dim_y: int,
    output_dir: str,
    func_kwargs: dict,
    config: MultiCatConfig,
    fidelity: bool = False,
) -> None:
    optimizer = config.experiment.optimizer
    if optimizer == "catcma":
        run_catcma_multicat_experiment(
            fn_name, func, dim_x, K, dim_y, output_dir, func_kwargs, config
        )
    elif optimizer == "asng":
        run_asng_multicat_experiment(
            fn_name, func, dim_x, K, dim_y, output_dir, func_kwargs, config, fidelity
        )
    else:
        raise ValueError(f"Unknown optimizer: '{optimizer}'")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Run multi-category experiment (Type-II interaction)"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/catcma_5_5_k3.yaml",
        help="Path to YAML config file",
    )
    parser.add_argument("--seed", type=int, default=None, help="Override seed from config")
    parser.add_argument(
        "--output-dir", type=str, default=None, help="Override output directory from config"
    )
    parser.add_argument("--cat-k", type=int, default=None, help="Override cat_k from config")
    parser.add_argument(
        "--alpha", type=int, default=None, help="Override func_alpha from config (single value)"
    )
    parser.add_argument(
        "--max-f-eval",
        type=int,
        default=1_000_000,
        help="Function evaluation budget (default: 1e6)",
    )
    parser.add_argument(
        "--fidelity",
        action="store_true",
        help="(ASNG only) log ranking fidelity vs. the exact lower-level optimum "
        "as fid_* columns of the log CSV; not counted as function evaluations",
    )
    parser.add_argument(
        "--safeguard",
        default=None,
        choices=list(SAFEGUARD_PRESETS),
        help="(ASNG only) override the config's early-stopping safeguard fields with a "
        "preset from ura.common.SAFEGUARD_PRESETS",
    )
    parser.add_argument(
        "--max-iter-lower",
        type=int,
        default=None,
        help="Override bilevel_asng.max_iter_lower from the config",
    )
    args = parser.parse_args()

    config = MultiCatConfig.from_yaml(args.config)
    if args.safeguard is not None:
        sg = {"min_lower_progress": 0, "refine_top": 0, "refine_every": 0,
              **SAFEGUARD_PRESETS[args.safeguard]}
        for k, v in sg.items():
            setattr(config.bilevel_asng, k, v)
    if args.seed is not None:
        config.experiment.seed = args.seed
    if args.output_dir is not None:
        config.experiment.output_dir = args.output_dir
    if args.cat_k is not None:
        config.experiment.cat_k = args.cat_k
    if args.max_iter_lower is not None:
        config.bilevel_asng.max_iter_lower = args.max_iter_lower
    if args.alpha is not None:
        config.experiment.func_alpha = [args.alpha]

    exp = config.experiment
    dim_x, K, dim_y = exp.dim_cat, exp.cat_k, exp.dim_cont

    assert K >= 2, "cat_k must be >= 2"

    config.catcma.max_f_eval = args.max_f_eval
    config.bilevel_asng.max_f_calls = args.max_f_eval

    if exp.output_dir:
        output_dir_base = exp.output_dir
    else:
        output_dir_base = get_output_dir_base(args.config)

    matrices = generate_matrices_multicat(
        dim_cat=dim_x, K=K, dim_con=dim_y, seed=exp.matrix_seed
    )

    alphas = exp.func_alpha if exp.func_alpha else [1, 2, 4, 8, 16]

    # Select the right function variant based on optimizer
    if exp.optimizer == "asng":
        fn_type_II = interaction_type_II_multicat_from_index
    else:
        fn_type_II = interaction_type_II_multicat

    for anisotropy in exp.anisotropy:
        use_mahalanobis = anisotropy in ("RE", "RE-illcond")
        illcond = anisotropy == "RE-illcond"
        eigenvalues = (
            matrices["eigenvalues_illcond"] if illcond else matrices["eigenvalues_standard"]
        )

        for mapping in exp.mapping:
            fn_name = f"Type-II-multicat-K{K}-{mapping}-{anisotropy}"

            for alpha in alphas:
                output_dir = f"{output_dir_base}/{fn_name}/alpha_{alpha}"

                func_kwargs = {
                    "K": K,
                    "V_opt_standard": matrices["V_opt_standard"],
                    "U_opt_standard": matrices["U_opt_standard"],
                    "b_opt": matrices["b_opt"],
                    "M": matrices["M"],
                    "eigenvalues": eigenvalues,
                    "alpha": alpha,
                    "optimal_x_mapping": mapping,
                    "use_mahalanobis": use_mahalanobis,
                }

                run_experiment(
                    fn_name=fn_name,
                    func=fn_type_II,
                    dim_x=dim_x,
                    K=K,
                    dim_y=dim_y,
                    output_dir=output_dir,
                    func_kwargs=func_kwargs,
                    config=config,
                    fidelity=args.fidelity,
                )


if __name__ == "__main__":
    main()
