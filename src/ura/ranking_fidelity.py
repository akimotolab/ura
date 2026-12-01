"""Ranking-fidelity diagnostics for URA (reviewer 2, comment 1).

At the point where URA's early-stopping loop terminates, the upper-level
optimizer receives an *approximate* ranking of the lambda_x candidates under
Phi_tilde(x) = F(x, y_hat(x)).  These helpers compare that ranking with the
*true* ranking under Phi(x) = F(x, y*(x)), where y*(x) is a reference
lower-level solution (closed form for all benchmarks used in the paper).

The oracle is never counted towards the function-evaluation budget: it is a
measurement device only and does not influence the search.



"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np
from scipy.stats import kendalltau

# oracle(x) -> (Phi_true(x), f_lower*(x)); f_lower* is the optimal lower-level
# objective value, used to report the lower-level optimality gap of y_hat.
FidelityOracle = Callable[[np.ndarray], "tuple[float, float]"]

FIDELITY_COLUMNS = [
    "fid_tau_true",       # Kendall tau-b(Phi_tilde, Phi_true) over all candidates
    "fid_top_precision",  # frac. of approx. top-mu that are truly in the top-mu (tie-aware)
    "fid_bot_precision",  # same for the bottom-mu (only meaningful for ASNG-style negative utilities)
    "fid_best_regret",    # Phi_true(approx. best) - min Phi_true
    "fid_best_correct",   # 1 if approx. best is (one of) the truly best
    "fid_upper_err_med",  # median |Phi_tilde - Phi_true|
    "fid_lower_gap_med",  # median f_lower(x, y_hat) - f_lower*(x)
    "fid_lower_gap_max",  # max    f_lower(x, y_hat) - f_lower*(x)
    "fid_n_rounds",       # number of early-stopping rounds URA performed
]


def _tau(a: np.ndarray, b: np.ndarray) -> float:
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        # A constant vector carries no ranking information; tau is undefined.
        return float("nan")
    t, _ = kendalltau(a, b)  # tau-b: handles ties in either argument
    return float(t)


def _set_precision(order_approx: np.ndarray, phi_true: np.ndarray, mu: int, top: bool) -> float:
    """Fraction of the approx. selected set that the true ranking would also select.

    Tie-aware: a candidate counts as correct if its true value is no worse than
    the mu-th best (or worst) true value, so swapping exactly tied candidates
    is never counted as an error.
    """
    if mu <= 0:
        return float("nan")
    sorted_true = np.sort(phi_true)
    if top:
        sel = order_approx[:mu]
        thr = sorted_true[mu - 1]
        ok = phi_true[sel] <= thr
    else:
        sel = order_approx[-mu:]
        thr = sorted_true[-mu]
        ok = phi_true[sel] >= thr
    return float(np.mean(ok))


def fidelity_metrics(
    phi_approx: np.ndarray,
    phi_true: np.ndarray,
    mu_top: int,
    mu_bottom: int = 0,
    f_lower_approx: Optional[np.ndarray] = None,
    f_lower_star: Optional[np.ndarray] = None,
    n_rounds: int = 0,
    tie_atol: float = 1e-12,
) -> dict[str, float]:
    phi_approx = np.asarray(phi_approx, dtype=float)
    phi_true = np.asarray(phi_true, dtype=float)
    order = np.argsort(phi_approx, kind="stable")
    best = order[0]
    regret = float(phi_true[best] - phi_true.min())

    out = {
        "fid_tau_true": _tau(phi_approx, phi_true),
        "fid_top_precision": _set_precision(order, phi_true, mu_top, top=True),
        "fid_bot_precision": _set_precision(order, phi_true, mu_bottom, top=False),
        "fid_best_regret": regret,
        "fid_best_correct": float(regret <= tie_atol),
        "fid_upper_err_med": float(np.median(np.abs(phi_approx - phi_true))),
        "fid_lower_gap_med": float("nan"),
        "fid_lower_gap_max": float("nan"),
        "fid_n_rounds": float(n_rounds),
    }
    if f_lower_approx is not None and f_lower_star is not None:
        gap = np.asarray(f_lower_approx, dtype=float) - np.asarray(f_lower_star, dtype=float)
        out["fid_lower_gap_med"] = float(np.median(gap))
        out["fid_lower_gap_max"] = float(np.max(gap))
    return out


def evaluate_oracle(oracle: FidelityOracle, xs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    vals = [oracle(x) for x in xs]
    return (
        np.array([v[0] for v in vals], dtype=float),
        np.array([v[1] for v in vals], dtype=float),
    )


def positive_weight_count(upper_cma) -> int:
    """Number of candidates that receive positive recombination weight in (dd-)CMA-ES."""
    return int(np.sum(np.asarray(upper_cma.w) > 0))


def solver_fidelity(solver, mu_top: int, mu_bottom: int = 0) -> dict[str, float]:
    """Fidelity metrics for the ranking a URA solver just handed to its upper level.

    Reads ``solver.x``, ``solver.f_upper_min`` (Phi_tilde), ``solver.f_lower_min``
    (f_lower(x, y_hat)) and ``solver._n_rounds``.  Returns {} if no oracle is set.
    """
    oracle = getattr(solver, "fidelity_oracle", None)
    if oracle is None:
        return {}
    phi_true, fl_star = evaluate_oracle(oracle, solver.x)
    return fidelity_metrics(
        solver.f_upper_min,
        phi_true,
        mu_top=mu_top,
        mu_bottom=mu_bottom,
        f_lower_approx=solver.f_lower_min,
        f_lower_star=fl_star,
        n_rounds=getattr(solver, "_n_rounds", 0),
    )
