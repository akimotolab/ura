import json
import os
from datetime import datetime
from multiprocessing import Pool, cpu_count
from typing import Callable, Optional

import numpy as np
from numpy.typing import NDArray
from scipy.stats import iqr

from ura.benchmarks import minmax as ff
from ura.benchmarks.smd import SMD_PROBLEMS
from ura.bilevel_cma import BilevelCMA

WRA_FUNCTION_NAMES: dict[str, str] = {
    "WRA1": "flxly",
    "WRA2": "fcnc",
    "WRA3": "fncc",
    "WRA4": "fmsp",
    "WRA5": "fqcc",
    "WRA6": "fnsscc",
    "WRA7": "fnscc",
    "WRA8": "fnscnsc",
    "WRA9": "fcvncc",
    "WRA10": "fc4",
    "WRA11": "fellqcc",
}

URA_PARAMS = dict(
    cmax=1,
    Vxmin=1e-12,
    Vymin=1e-4,
    Cxmax=1e7,
    Cymax=1e7,
    gap_tolerance_x=1e-6,
    gap_tolerance_y=1e-6,
    gap_window_size_x=60,
    gap_window_size_y=20,
    max_iter_lower=50,
    restart=True,
)

EXPERIMENT_CONFIGS = {
    "standard": {},
    "ablate_es": {"tau_thr": 1.1},
    "ablate_ws_a": {"n_omega": 1},
    "ablate_ws_b": {"n_omega": 1, "reset_all": True},
}


def run_optimize(
    optimizer: BilevelCMA,
    output_dir: str,
    output_name: str,
    true_upper_min: float = 0.0,
    true_lower_min: float = 0.0,
):
    f_upper_min, f_lower_min, f_upper_calls, f_lower_calls, x_min, y_min, log_df = (
        optimizer.optimize()
    )
    os.makedirs(output_dir, exist_ok=True)
    log_df.to_csv(f"{output_dir}/{output_name}_log.csv", index=False)
    with open(f"{output_dir}/{output_name}_final.csv", "w") as f:
        f.write(f"f_upper_acc,{np.abs(f_upper_min - true_upper_min)}\n")
        f.write(f"f_lower_acc,{np.abs(f_lower_min - true_lower_min)}\n")
        f.write(f"f_upper_calls,{f_upper_calls}\n")
        f.write(f"f_lower_calls,{f_lower_calls}\n")
    # returned solution, for the lower-level optimality gap at the end of the run
    np.savetxt(f"{output_dir}/{output_name}_best.csv",
               np.concatenate([[f_upper_min, f_lower_min], np.ravel(x_min), np.ravel(y_min)])[None],
               delimiter=",")
    return f_upper_min, f_lower_min, f_upper_calls, f_lower_calls, x_min, y_min, log_df


def run_experiment(
    fn_name: str,
    f_upper: Callable[[NDArray, NDArray], float],
    f_lower: Optional[Callable[[NDArray, NDArray], float]],
    dim_x: int,
    dim_y: int,
    xb: NDArray,
    yb: NDArray,
    n_runs: int,
    output_dir: str,
    true_upper_min: float = 0.0,
    true_lower_min: float = 0.0,
    n_workers: Optional[int] = None,
    **ura_overrides,
) -> dict:
    if n_workers is None:
        n_workers = min(n_runs, cpu_count() - 1 or 1)

    ura_params = {**URA_PARAMS, **ura_overrides}

    with Pool(n_workers) as pool:
        out = pool.starmap(
            run_optimize,
            zip(
                [
                    BilevelCMA(
                        f_upper,
                        f_lower,
                        dim_x,
                        dim_y,
                        xb,
                        yb,
                        is_x_bounded=True,
                        is_y_bounded=True,
                        true_upper_min=true_upper_min,
                        random_seed=run_no,
                        **ura_params,
                    )
                    for run_no in range(n_runs)
                ],
                [output_dir] * n_runs,
                [f"{fn_name}_{dim_x}_{dim_y}_{run_no}" for run_no in range(n_runs)],
                [true_upper_min] * n_runs,
                [true_lower_min] * n_runs,
            ),
        )

    results = compute_results(
        out=out,
        true_upper_min=true_upper_min,
        true_lower_min=true_lower_min,
    )

    print_results(
        fn_name=fn_name,
        dim_x=dim_x,
        dim_y=dim_y,
        n_runs=n_runs,
        results=results,
    )

    return results


def compute_results(
    out: list,
    true_upper_min: float,
    true_lower_min: float,
) -> dict:
    """Compute results dictionary for a single problem."""
    f_upper_acc_raw = [float(abs(res[0] - true_upper_min)) for res in out]
    f_lower_acc_raw = [float(abs(res[1] - true_lower_min)) for res in out]
    f_upper_calls_raw = [int(res[2]) for res in out]
    f_lower_calls_raw = [int(res[3]) for res in out]

    # For median/iqr calculations, clamp accuracy to 1e-6
    f_upper_acc_clamped = np.maximum(np.array(f_upper_acc_raw), 1e-6)
    f_upper_calls_arr = np.array(f_upper_calls_raw)
    f_lower_calls_arr = np.array(f_lower_calls_raw)

    total_calls_raw = [u + l for u, l in zip(f_upper_calls_raw, f_lower_calls_raw)]
    total_calls_arr = np.array(total_calls_raw)

    return {
        "upper_accuracy": {
            "median": float(np.median(f_upper_acc_clamped)),
            "iqr": float(iqr(f_upper_acc_clamped)),
            "raw": f_upper_acc_raw,
        },
        "lower_accuracy": {
            "median": float(np.median(f_lower_acc_raw)),
            "iqr": float(iqr(f_lower_acc_raw)),
            "raw": f_lower_acc_raw,
        },
        "upper_fe": {
            "median": float(np.median(f_upper_calls_arr)),
            "iqr": float(iqr(f_upper_calls_arr)),
            "raw": f_upper_calls_raw,
        },
        "lower_fe": {
            "median": float(np.median(f_lower_calls_arr)),
            "iqr": float(iqr(f_lower_calls_arr)),
            "raw": f_lower_calls_raw,
        },
        "total_fe": {
            "median": float(np.median(total_calls_arr)),
            "iqr": float(iqr(total_calls_arr)),
            "raw": total_calls_raw,
        },
    }


def print_results(
    fn_name: str,
    dim_x: int,
    dim_y: int,
    n_runs: int,
    results: dict,
):
    def fmt(val: float) -> str:
        return f"{val:.2E}".replace("E-0", "E-").replace("E+0", "E+")

    print(f" {fn_name} ({dim_x}+{dim_y}, {n_runs} runs) ".center(35, "="))

    print(f"f_u acc  : median {fmt(results['upper_accuracy']['median'])} ({fmt(results['upper_accuracy']['iqr'])})")
    print(f"f_u call : median {fmt(results['upper_fe']['median'])} ({fmt(results['upper_fe']['iqr'])})")

    print("-" * 35)

    print(f"f_l acc  : median {fmt(results['lower_accuracy']['median'])} ({fmt(results['lower_accuracy']['iqr'])})")
    print(f"f_l call : median {fmt(results['lower_fe']['median'])} ({fmt(results['lower_fe']['iqr'])})")

    print("-" * 35)

    print(f"tot call : median {fmt(results['total_fe']['median'])} ({fmt(results['total_fe']['iqr'])})")

    print("=" * 35)


def save_summary(summary: dict, output_dir: str):
    """Save the summary dictionary to a JSON file."""
    os.makedirs(output_dir, exist_ok=True)
    output_path = f"{output_dir}/summary.json"
    with open(output_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Summary saved to {output_path}")


if __name__ == "__main__":
    import argparse

    from ura.common import SAFEGUARD_PRESETS
    from ura.fidelity_oracles import minmax_oracle, smd_oracle

    ap = argparse.ArgumentParser()
    ap.add_argument("--n-runs", type=int, default=20)
    ap.add_argument("--dim", type=int, default=20, help="dim_x = dim_y")
    ap.add_argument("--configs", default=",".join(EXPERIMENT_CONFIGS),
                    help="comma-separated subset of " + ",".join(EXPERIMENT_CONFIGS))
    ap.add_argument("--problems", default=None,
                    help="comma-separated subset, e.g. SMD1,SMD6,WRA2 (default: all)")
    ap.add_argument("--fidelity", action="store_true",
                    help="log ranking fidelity vs. the analytic lower-level optimum "
                         "(fid_* columns; not counted as function evaluations)")
    ap.add_argument("--safeguard", default="none", choices=list(SAFEGUARD_PRESETS),
                    help="early-stopping safeguard preset (ura.common.SAFEGUARD_PRESETS); "
                         "results go to <config>+sg-<name>/")
    ap.add_argument("--output-base", default="out")
    ap.add_argument("--output-dir", default=None,
                    help="write here instead of <output-base>/<timestamp>")
    ap.add_argument("--max-iter-lower", type=int, default=None,
                    help="override URA_PARAMS['max_iter_lower'] (default 50)")
    cli = ap.parse_args()

    n_runs = cli.n_runs
    dim_x, dim_y = cli.dim, cli.dim
    output_base = cli.output_base
    n_workers = None
    selected = None if cli.problems is None else set(cli.problems.split(","))
    if cli.max_iter_lower is not None:
        URA_PARAMS["max_iter_lower"] = cli.max_iter_lower

    timestamp = datetime.now().strftime("%y%m%d_%H%M%S")
    timestamp_dir = f"{output_base}/{timestamp}"
    if cli.output_dir is not None:
        timestamp_dir = cli.output_dir

    summary: dict[str, dict[str, dict]] = {}

    for config_name in cli.configs.split(","):
        config_params = {**EXPERIMENT_CONFIGS[config_name], **SAFEGUARD_PRESETS[cli.safeguard]}
        if cli.safeguard != "none":
            config_name = f"{config_name}+sg-{cli.safeguard}"
        output_dir = f"{timestamp_dir}/{config_name}"
        print(f" Running {config_name} ".center(35, "*"))
        for key, value in config_params.items():
            print(f"* {key} = {value}".ljust(34) + "*")
            print("*" * 35)

        summary[config_name] = {}

        for fn_name, attr in WRA_FUNCTION_NAMES.items():
            if selected is not None and fn_name not in selected:
                continue
            true_upper_min = 6.6 * dim_x if fn_name == "WRA3" else 0.0

            B = ff.setB(dim_y, dim_x, 1).setB()

            xb = np.array([[-3.0] * dim_x, [3.0] * dim_x])
            yb = np.array([[-3.0] * dim_y, [3.0] * dim_y])

            f_upper = getattr(ff.minmaxf(B, yb[:, 0], xb[:, 0]), attr)
            fid = {"fidelity_oracle": minmax_oracle(fn_name, f_upper, B, yb)} if cli.fidelity else {}

            results = run_experiment(
                fn_name=fn_name,
                f_upper=f_upper,
                f_lower=None,
                dim_x=dim_x,
                dim_y=dim_y,
                xb=xb,
                yb=yb,
                n_runs=n_runs,
                output_dir=output_dir,
                true_upper_min=true_upper_min,
                true_lower_min=-true_upper_min,
                n_workers=n_workers,
                **config_params,
                **fid,
            )
            summary[config_name][fn_name] = results

        # SMD problems
        for SMD in SMD_PROBLEMS:
            smd = SMD(dim_x, dim_y)
            fn_name = smd.__class__.__name__
            if selected is not None and fn_name not in selected:
                continue
            fid = {"fidelity_oracle": smd_oracle(smd)} if cli.fidelity else {}

            results = run_experiment(
                fn_name=fn_name,
                f_upper=smd.f_upper,
                f_lower=smd.f_lower,
                dim_x=dim_x,
                dim_y=dim_y,
                xb=smd.xu_bound,
                yb=smd.xl_bound,
                n_runs=n_runs,
                output_dir=output_dir,
                true_upper_min=0.0,
                true_lower_min=0.0,
                n_workers=n_workers,
                **config_params,
                **fid,
            )
            summary[config_name][fn_name] = results

        print("*" * 35)

    save_summary(summary, timestamp_dir)

