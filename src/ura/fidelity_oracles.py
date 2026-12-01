"""Reference lower-level solutions for the benchmarks used in the paper.

Each factory returns ``oracle(x) -> (Phi_true(x), f_lower*(x))`` for use with
:mod:`ura.ranking_fidelity`, where ``Phi_true(x) = F(x, y*(x))``.  All y*(x)
are closed-form, so the reference is exact (up to floating point); see
``experiments/fidelity/validate_oracles.py`` for a numerical cross-check.

Non-unique lower-level optima
-----------------------------
* SMD5/SMD8: ``xl2`` enters only through ``xl2**2`` / ``xl2**3``; for SMD5
  both signs of ``sqrt(|xu2|)`` are optimal but give the same F, so Phi is
  well defined.
* SMD6: the paired coordinates ``xl1[q:]`` only need to satisfy
  ``xl1[q+2j+1] = xl1[q+2j]`` and the upper level *penalizes* their norm.
  The known optimum F* = 0 corresponds to the **optimistic** choice (the
  response that is best for the leader, i.e. zero), so we use that.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from .benchmarks import minmax as mm
from .benchmarks import smd as smd_mod
from .benchmarks.mixed_categorical_multi import cat_f_multicat

Oracle = Callable[[np.ndarray], "tuple[float, float]"]


# --------------------------------------------------------------------------- SMD
def smd_y_star(problem: smd_mod.SMDBase, xu: np.ndarray) -> np.ndarray:
    p, q, r, s = problem.p, problem.q, problem.r, problem.s
    xu2 = np.asarray(xu)[p:]
    name = type(problem).__name__
    if name in ("SMD5", "SMD8"):
        xl1 = np.ones(q + s)
    else:
        xl1 = np.zeros(q + s)  # SMD6: optimistic choice for the paired block
    xl2 = {
        "SMD1": lambda: np.arctan(xu2),
        "SMD2": lambda: np.exp(xu2),
        "SMD3": lambda: np.arctan(xu2**2),
        "SMD4": lambda: np.exp(np.abs(xu2)) - 1.0,
        "SMD5": lambda: np.sqrt(np.abs(xu2)),
        "SMD6": lambda: xu2.copy(),
        "SMD7": lambda: np.exp(xu2),
        "SMD8": lambda: np.cbrt(xu2),
    }[name]()
    assert xl2.shape == (r,)
    return np.concatenate([xl1, xl2])


class smd_oracle:
    def __init__(self, problem: smd_mod.SMDBase) -> None:
        self.problem = problem

    def __call__(self, x):
        y = smd_y_star(self.problem, x)
        return float(self.problem.f_upper(x, y)), float(self.problem.f_lower(x, y))


# ---------------------------------------------------------------- WRA (min-max)
WRA_INDEX = {f"WRA{i}": i for i in range(1, 12)}


class minmax_oracle:
    """Min-max problems: the follower maximizes f, i.e. f_lower = -f.

    ``yb`` is the (2, dim_y) bound array used by the experiment.
    """

    def __init__(self, fn_name: str, f: Callable, B: np.ndarray, yb: np.ndarray) -> None:
        self.f = f
        self.worst = mm.call_worst(WRA_INDEX[fn_name], yb[:, 0], yb.shape[1], B)

    def __call__(self, x):
        v = float(self.f(x, self.worst.yworst(x)))
        return v, -v


# ------------------------------------------------------- grey-box (qcoupling)
class qcoupling_oracle:
    """f(x, y) = 1/2||x||^2 + 1/2 (y-Cx)^T A (y-Cx); single objective.

    Unconstrained, y*(x) = Cx.  The solvers keep y inside the box ``yb``, so when
    Cx leaves the box we solve the (strictly convex) box-constrained QP to high
    accuracy with L-BFGS-B instead.
    """

    def __init__(self, f_upper: Callable, df_lower: Callable, C_mat: np.ndarray,
                 yb: "np.ndarray | None" = None) -> None:
        self.f_upper, self.df_lower, self.C_mat, self.yb = f_upper, df_lower, C_mat, yb

    def __call__(self, x):
        y = self.C_mat @ x
        if self.yb is not None and (np.any(y < self.yb[0]) or np.any(y > self.yb[1])):
            from scipy.optimize import minimize

            r = minimize(
                lambda yy: self.f_upper(x, yy),
                np.clip(y, self.yb[0], self.yb[1]),
                jac=lambda yy: self.df_lower(x, yy),
                method="L-BFGS-B",
                bounds=list(zip(self.yb[0], self.yb[1])),
                options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 10000},
            )
            y = r.x
        v = float(self.f_upper(x, y))
        return v, v


# --------------------------------------------------- mixed-categorical (Type II)
class multicat_type_ii_oracle:
    """Type-II: f(c, y) = cat_f(c) + ||y - y_opt(c)||_A^2 with unbounded y, so
    min_y f = cat_f(c).  ``mode='equal'`` means F = f, hence Phi = f_lower*."""

    def __init__(self, K: int) -> None:
        self.K = K

    def __call__(self, x_idx):
        c_flat = np.eye(self.K)[np.asarray(x_idx, dtype=int)].flatten()
        v = cat_f_multicat(c_flat, self.K)
        return v, v


# ------------------------------------------------- AR coating (numerical reference)
class ar_coating_oracle:
    """Reference for the broadband AR-coating benchmark (no closed form).

    Phi(c) = min_d R(c, d) over thicknesses d in [0, t_max]^N, estimated by
    multi-start L-BFGS-B with the analytic gradient from ``n_starts`` scrambled
    Sobol points, cached per material stack.  On test stacks, 1024 starts were
    reproducible across Sobol seeds and never beaten by differential evolution,
    whereas 64-256 starts sometimes were (thickness landscapes are strongly
    multimodal).  It remains a high-accuracy estimate, not a certificate.

    ``table`` optionally maps stack tuples to precomputed values (e.g. from an
    exhaustive sweep).  The ``problem_kw`` must match how the problem was built;
    ``mode='equal'`` means F = f, hence Phi = f_lower*.
    """

    def __init__(self, n_starts: int = 1024, seed: int = 1, table=None, **problem_kw) -> None:
        self.problem_kw = problem_kw
        self.n_starts, self.seed = n_starts, seed
        self.cache: dict = dict(table or {})

    def solve(self, c_idx):
        from scipy.optimize import minimize
        from scipy.stats import qmc

        from .benchmarks.ar_coating import _problem

        p = _problem(**self.problem_kw)
        c = np.asarray(c_idx, dtype=int)
        starts = qmc.Sobol(p.n_layers, scramble=True, seed=self.seed).random(self.n_starts)
        best = (np.inf, None)
        for s in starts:
            r = minimize(lambda d: p.mean_reflectance_and_grad(c, d), s * p.t_max, jac=True,
                         method="L-BFGS-B", bounds=[(0.0, p.t_max)] * p.n_layers)
            if r.fun < best[0]:
                best = (float(r.fun), r.x)
        return best

    @classmethod
    def from_csv(cls, path: str, **kw) -> "ar_coating_oracle":
        """Load a table written by experiments/ar_coating/sweep_reference.py."""
        import csv

        with open(path) as f:
            rows = list(csv.DictReader(f))
        n = sum(k.startswith("c_") for k in rows[0])
        table = {tuple(int(r[f"c_{i}"]) for i in range(n)): float(r["phi"]) for r in rows}
        return cls(table=table, **kw)

    def __call__(self, x_idx):
        key = tuple(int(v) for v in np.asarray(x_idx))
        if key not in self.cache:
            self.cache[key] = self.solve(key)[0]
        v = self.cache[key]
        return v, v
