"""Compare mixed-categorical optimizers on the broadband AR-coating benchmark.

One run = one method x one seed.  Methods:

  asng-lbfgs       URA: ASNG upper / warm-started L-BFGS lower (analytic gradient)
  asng-lbfgs-noes  same, early stopping off (tau_thr > 1)
  asng-cma         URA: ASNG upper / CMA-ES lower   (config/asng_5_5_k5_warm_earlystop.yaml)
  asng-cma-noes    same, early stopping off         (config/asng_5_5_k5_warm_noearlystop.yaml)
  catcma           CatCMA                           (config/catcma_5_5_k5.yaml)
  icatcma          ICatCMA                          (config/icatcma_5_5_k5.yaml)

The ASNG-CMA, CatCMA and ICatCMA runs reuse the paper's mixed-categorical
drivers and YAML settings unchanged; only the objective, target and budget
differ.  Black-box methods see thicknesses through a mirror map of an
unbounded variable into [0, t_max]; the L-BFGS method works in nm directly.

Target: the best-known optimum Phi* from the exhaustive reference table
(sweep_reference.py), success = best value <= Phi* + tol.  Without a table,
runs are fixed-budget (target -inf).

Every run writes OUT/<method>/seed_<s>_trace.csv with
  f_eval   objective evaluations so far (upper + lower; gradients excluded)
  grad_eval  gradient evaluations so far (L-BFGS only, else 0)
  best     best mean reflectance (%) found so far
plus the method's native log files in the same folder.

    uv run python run_ar_coating.py --method asng-lbfgs --seed 0 \
        --table reference_5x5.csv --out out
"""

import argparse
import csv
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
MC = os.path.join(HERE, "..", "mixed_categorical")
sys.path.insert(0, MC)

from config_multi import MultiCatConfig  # noqa: E402
from run_experiment_multi import (  # noqa: E402
    run_asng_multicat_experiment,
    run_catcma_multicat_experiment,
)

from ura.benchmarks.ar_coating import (  # noqa: E402
    ARCoating,
    ar_coating_from_index,
    ar_coating_from_onehot,
    ar_coating_thickness,
    ar_coating_thickness_grad,
)
from ura.bilevel_asng_lbfgs import BilevelASNGLBFGS  # noqa: E402
from ura.fidelity_oracles import ar_coating_oracle  # noqa: E402

YAML = {
    "asng-cma": "asng_5_5_k5_warm_earlystop.yaml",
    "asng-cma-noes": "asng_5_5_k5_warm_noearlystop.yaml",
    "catcma": "catcma_5_5_k5.yaml",
    "icatcma": "icatcma_5_5_k5.yaml",
}
METHODS = ["asng-lbfgs", "asng-lbfgs-noes", *YAML]


def load_target(table):
    if table is None:
        return -np.inf
    df = pd.read_csv(table)
    return float(df["phi"].min())


def asng_total_calls(log, mode):
    if mode in ("equal", "minmax"):
        return log["lower_call_count"]
    return log["lower_call_count"] + log["upper_call_count"]


def write_trace(path, f_eval, grad_eval, values):
    best = np.minimum.accumulate(np.asarray(values, dtype=float))
    pd.DataFrame({"f_eval": f_eval, "grad_eval": grad_eval, "best": best}).to_csv(path, index=False)


def run_lbfgs(a, p, target, out_dir, oracle):
    yb = np.array([[0.0] * p.n_layers, [p.t_max] * p.n_layers])
    asng = MultiCatConfig.from_yaml(os.path.join(MC, "config", YAML["asng-cma"])).bilevel_asng
    o = BilevelASNGLBFGS(
        ar_coating_thickness, None, p.n_layers, p.n_layers, yb, ar_coating_thickness_grad,
        cat_k=p.K, lambda_x=asng.lambda_x, alpha=asng.alpha, delta_init=asng.delta_init,
        single_objective=True, true_upper_min=target, gap_tolerance_x=a.tol,
        tau_thr=2.0 if a.method.endswith("noes") else asng.tau_thr,
        max_f_calls=a.max_f_eval, random_seed=a.seed, restart=True, fidelity_oracle=oracle,
        **({"max_iter_lower": a.max_iter_lower} if a.max_iter_lower is not None else {}),
    )
    F, _, _, _, x_best, d_best, log = o.optimize()
    log.to_csv(os.path.join(out_dir, f"seed_{a.seed}_log.csv"), index=False)
    write_trace(os.path.join(out_dir, f"seed_{a.seed}_trace.csv"),
                log["lower_call_count"] + log["upper_call_count"], log["grad_call_count"],
                log["f_upper_min"])
    return F, x_best, d_best


def run_reused(a, p, target, out_dir, oracle):
    cfg = MultiCatConfig.from_yaml(os.path.join(MC, "config", YAML[a.method]))
    cfg.experiment.seed = a.seed
    N, K = p.n_layers, p.K
    stem = f"cat_{N}_K{K}_cont_{N}_seed_{a.seed}"
    if a.method.startswith("asng"):
        b = cfg.bilevel_asng
        b.true_upper_min, b.gap_tolerance_x, b.max_f_calls = target, a.tol, a.max_f_eval
        if a.max_iter_lower is not None:
            b.max_iter_lower = a.max_iter_lower
        run_asng_multicat_experiment("ar_coating", ar_coating_from_index, N, K, N, out_dir,
                                     {"n_layers": N}, cfg, fidelity_oracle=oracle)
        log = pd.read_csv(os.path.join(out_dir, f"{stem}_log.csv"))
        # In mode "equal"/"minmax" BilevelASNG keeps ONE counter that both
        # upper_call_count and lower_call_count report; summing would double count.
        fe = asng_total_calls(log, b.mode)
        vals = log["f_upper_min"]
    else:
        c = cfg.catcma
        c.true_upper_min, c.gap_tolerance, c.max_f_eval = target, a.tol, a.max_f_eval
        run_catcma_multicat_experiment("ar_coating", ar_coating_from_onehot, N, K, N, out_dir,
                                       {"K": K, "n_layers": N}, cfg)
        log = pd.read_csv(os.path.join(out_dir, f"{stem}_log.csv"))
        fe, vals = log["f_eval"], log["f_value"]
    write_trace(os.path.join(out_dir, f"seed_{a.seed}_trace.csv"), fe, np.zeros(len(fe)), vals)
    return float(np.min(vals)), None, None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", choices=METHODS, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-layers", type=int, default=5)
    ap.add_argument("--max-f-eval", type=int, default=1_000_000)
    ap.add_argument("--tol", type=float, default=1e-6, help="success: best <= Phi* + tol (in %%)")
    ap.add_argument("--table", default=None, help="reference CSV from sweep_reference.py")
    ap.add_argument("--no-stop-at-target", action="store_true",
                    help="record success vs. the target but do not stop there; every run uses "
                         "the full budget (use when the target is only a bound, e.g. N > 5)")
    ap.add_argument("--target-value", type=float, default=None,
                    help="explicit target (overrides --table), e.g. the N=5 optimum as a "
                         "bound for N>5, since adding layers can only lower the optimum")
    ap.add_argument("--fidelity", action="store_true",
                    help="(URA methods) log ranking fidelity against the reference table")
    ap.add_argument("--max-iter-lower", type=int, default=None,
                    help="URA methods: cap on lower-level iterations per candidate and generation "
                         "(CMA-ES generations for asng-cma*, L-BFGS step() calls for asng-lbfgs*); "
                         "default: YAML value (50) / solver default (50)")
    ap.add_argument("--out", default="out")
    a = ap.parse_args()

    if a.n_layers != 5 and a.method != "asng-lbfgs" and a.method != "asng-lbfgs-noes":
        print("note: the reused YAML settings were tuned for 5 categorical variables")
    p = ARCoating(n_layers=a.n_layers)
    target = a.target_value if a.target_value is not None else load_target(a.table)
    oracle = None
    if a.fidelity:
        if a.table is None:
            sys.exit("--fidelity needs --table (computing references on the fly is too slow)")
        oracle = ar_coating_oracle.from_csv(a.table, n_layers=a.n_layers)
    out_dir = os.path.join(a.out, a.method)
    os.makedirs(out_dir, exist_ok=True)

    run = run_lbfgs if a.method.startswith("asng-lbfgs") else run_reused
    # The solvers stop when |f - target| < tol.  For a bound (N > 5) that is wrong:
    # the embedded N=5 optimum would stop a run that could still improve.
    stop_target = -np.inf if a.no_stop_at_target else target
    F, x_best, d_best = run(a, p, stop_target, out_dir, oracle)
    tr = pd.read_csv(os.path.join(out_dir, f"seed_{a.seed}_trace.csv"))
    hit = tr.index[tr["best"] <= target + a.tol]
    with open(os.path.join(out_dir, f"seed_{a.seed}_final.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "seed", "best", "target", "success", "f_eval_to_target",
                    "f_eval_total", "grad_eval_total"])
        w.writerow([a.method, a.seed, F, target, int(len(hit) > 0),
                    int(tr["f_eval"][hit[0]]) if len(hit) else "",
                    int(tr["f_eval"].iloc[-1]), int(tr["grad_eval"].iloc[-1])])
    msg = f"[{a.method} seed={a.seed}] best={F:.6f}% target={target:.6f}% success={len(hit) > 0}"
    if x_best is not None:
        msg += f" stack={[p.materials[i] for i in x_best]} d={np.round(d_best, 1).tolist()}"
    print(msg)


if __name__ == "__main__":
    main()
