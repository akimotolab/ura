"""Run exactly one SMD/WRA fidelity run (one problem, one config, one seed).

Same solver settings as experiments/continuous/run_experiment.py (it imports
URA_PARAMS / EXPERIMENT_CONFIGS from there), but single-process so that a
cluster scheduler can pack one job per physical core.

    uv run python run_single.py PROBLEM CONFIG RUN --out OUT_ROOT [--dim 20] [--safeguard NAME]

Writes OUT_ROOT/<CONFIG>[+sg-<SAFEGUARD>]/<PROBLEM>_<dim>_<dim>_<RUN>_{log,final}.csv.
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_experiment import EXPERIMENT_CONFIGS, URA_PARAMS, run_optimize  # noqa: E402

from ura.benchmarks import minmax as ff  # noqa: E402
from ura.benchmarks.minmax import WRA_FUNCTION_NAMES  # noqa: E402
from ura.benchmarks.smd import SMD_PROBLEMS  # noqa: E402
from ura.bilevel_cma import BilevelCMA  # noqa: E402
from ura.common import SAFEGUARD_PRESETS  # noqa: E402
from ura.fidelity_oracles import minmax_oracle, smd_oracle  # noqa: E402


def build(problem: str, dim: int, dy: int | None = None):
    dy = dim if dy is None else dy
    if problem in WRA_FUNCTION_NAMES:
        B = ff.setB(dim, dim, 1).setB()
        xb = np.array([[-3.0] * dim, [3.0] * dim])
        yb = np.array([[-3.0] * dim, [3.0] * dim])
        f = getattr(ff.minmaxf(B, yb[:, 0], xb[:, 0]), WRA_FUNCTION_NAMES[problem])
        t = 6.6 * dim if problem == "WRA3" else 0.0
        return dict(f_upper=f, f_lower=None, xb=xb, yb=yb, true_upper_min=t,
                    true_lower_min=-t, oracle=minmax_oracle(problem, f, B, yb))
    P = {c.__name__: c for c in SMD_PROBLEMS}[problem]
    p = P(dim, dy)
    return dict(f_upper=p.f_upper, f_lower=p.f_lower, xb=p.xu_bound, yb=p.xl_bound,
                true_upper_min=0.0, true_lower_min=0.0, oracle=smd_oracle(p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("problem")
    ap.add_argument("config", choices=list(EXPERIMENT_CONFIGS))
    ap.add_argument("run", type=int)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dim", type=int, default=20)
    ap.add_argument("--dx", type=int, default=None, help="upper-level dim (SMD only; overrides --dim)")
    ap.add_argument("--dy", type=int, default=None, help="lower-level dim (SMD only; overrides --dim)")
    ap.add_argument("--safeguard", default="none", choices=list(SAFEGUARD_PRESETS))
    ap.add_argument("--max-iter-lower", type=int, default=None,
                    help="override URA_PARAMS['max_iter_lower'] (default 50)")
    ap.add_argument("--tau-thr", type=float, default=None,
                    help="override the Kendall-tau early-stopping threshold (default 0.7)")
    ap.add_argument("--n-omega-mult", type=float, default=None,
                    help="set n_omega = round(mult * lambda_x) (default 3)")
    ap.add_argument("--cmax", type=int, default=None, help="override cmax (default 1)")
    a = ap.parse_args()

    dx = a.dim if a.dx is None else a.dx
    dy = a.dim if a.dy is None else a.dy
    if (dx != dy) and a.problem.startswith("WRA"):
        ap.error("WRA requires equal upper- and lower-level dimensions")
    d = build(a.problem, dx, dy)
    extra = {}
    if a.n_omega_mult is not None:
        lam = 4 + int(3 * np.log(dx))
        extra["n_omega"] = max(1, int(round(a.n_omega_mult * lam)))
    if a.cmax is not None:
        extra["cmax"] = a.cmax
    solver = BilevelCMA(
        d["f_upper"], d["f_lower"], dx, dy, d["xb"], d["yb"],
        is_x_bounded=True, is_y_bounded=True, true_upper_min=d["true_upper_min"],
        random_seed=a.run, fidelity_oracle=d["oracle"],
        **{**URA_PARAMS, **EXPERIMENT_CONFIGS[a.config], **SAFEGUARD_PRESETS[a.safeguard],
           **({} if a.max_iter_lower is None else {"max_iter_lower": a.max_iter_lower}),
           **({} if a.tau_thr is None else {"tau_thr": a.tau_thr}), **extra},
    )
    label = a.config if a.safeguard == "none" else f"{a.config}+sg-{a.safeguard}"
    if a.tau_thr is not None:
        label += f"+tau{a.tau_thr:g}"
    if a.n_omega_mult is not None:
        label += f"+nom{a.n_omega_mult:g}"
    if a.cmax is not None:
        label += f"+cmax{a.cmax}"
    if a.max_iter_lower is not None:
        label += f"+cap{a.max_iter_lower}"
    run_optimize(solver, os.path.join(a.out, label),
                 f"{a.problem}_{dx}_{dy}_{a.run}",
                 d["true_upper_min"], d["true_lower_min"])


if __name__ == "__main__":
    main()
