"""URA with ASNG at the upper level and warm-started L-BFGS at the lower level.

Mixed-categorical, grey-box: the categorical variables x (one category index
per variable) are searched by ASNG; the continuous variables y are optimized
for each candidate x by L-BFGS using the lower-level gradient df_lower(x, y).

This reuses the URA machinery of :class:`ura.bilevel_cma.BilevelCMALBFGS`
(warm-start pool of y and L-BFGS curvature pairs, Kendall-tau early stopping,
opt-in safeguards, ranking-fidelity logging) and only replaces the upper-level
solver.  As in :class:`ura.bilevel_asng.BilevelASNG`, duplicate categorical
candidates within a generation are solved once.

Function evaluations: every L-BFGS closure call evaluates f and its gradient
together; it is counted once in ``f_lower_calls`` and once in ``f_grad_calls``.
"""

from __future__ import annotations

import numpy as np
from pandas import DataFrame

from .asng import AdaptiveSNG
from .bilevel_asng import onehot_to_binary
from .bilevel_cma import BilevelCMALBFGS


class BilevelASNGLBFGS(BilevelCMALBFGS):
    def __init__(
        self,
        f_upper,
        f_lower,
        dim_x: int,
        dim_y: int,
        yb,
        df_lower,
        cat_k: int = 2,
        lambda_x: int = 8,
        # ASNG settings (same defaults as BilevelASNG)
        alpha: float = 1.5,
        delta_init: float = 1.0,
        Delta_max: float = np.inf,
        init_theta=None,
        max_restarts: int = 10**9,
        gap_window_size_x: int = 50,
        **kwargs,
    ) -> None:
        self.cat_k = cat_k
        self.alpha = alpha
        self.delta_init = delta_init
        self.Delta_max = Delta_max
        self.init_theta = init_theta
        self.max_restarts = max_restarts
        self.n_restarts = 0
        # x bounds are only used by the parent to draw an (unused) CMA mean.
        xb = np.array([[0.0] * dim_x, [cat_k - 1.0] * dim_x])
        super().__init__(
            f_upper, f_lower, dim_x, dim_y, xb, yb, df_lower,
            lambda_x=lambda_x, is_x_bounded=False, gap_window_size_x=gap_window_size_x,
            **kwargs,
        )
        self.x = np.zeros((self.lambda_x, dim_x), dtype=int)

    # ------------------------------------------------------------ upper level
    def _make_upper_cma(self):  # called by the parent constructor
        return AdaptiveSNG(
            np.full(self.dim_x, self.cat_k),
            alpha=self.alpha,
            delta_init=self.delta_init,
            lam=self.lambda_x,
            Delta_max=self.Delta_max,
            init_theta=self.init_theta,
            random_seed=self.rng.integers(999999),
        )

    @property
    def upper_asng(self):
        return self.upper_cma

    def _mu_top(self) -> int:
        # ASNG utility: +1/mu for the best ceil(lambda/4), -1/mu for the worst
        return int(np.ceil(0.25 * self.lambda_x))

    _mu_bottom = _mu_top

    # ------------------------------------------------------------------- URA
    def ura(self):
        """Run the parent URA on the distinct categorical candidates only."""
        full_x = self.x
        lam = self.lambda_x
        uniq, inv = np.unique(full_x, axis=0, return_inverse=True)
        inv = inv.reshape(-1)
        self.x, self.lambda_x = uniq, len(uniq)
        try:
            _, y_tilde_u = super().ura()
        finally:
            self.x, self.lambda_x = full_x, lam
        self.f_upper_min = self.f_upper_min[inv]
        self.f_lower_min = self.f_lower_min[inv]
        self.k_min = self.k_min[inv]
        y_tilde = y_tilde_u[inv]
        if self.fidelity_oracle is not None:  # recompute on the full population
            from .ranking_fidelity import solver_fidelity

            self.fidelity_log = solver_fidelity(self, self._mu_top(), self._mu_bottom())
        return np.argsort(self.f_upper_min), y_tilde

    # -------------------------------------------------------------- main loop
    def _reset_solvers(self) -> None:
        self.y, self.lbfgs_state = self._init_pool()
        self.p = np.ones(self.n_omega)
        self.upper_cma = self._make_upper_cma()

    def optimize(self, on_step=None):
        from collections import deque

        from .ranking_fidelity import FIDELITY_COLUMNS

        hist = deque(maxlen=self.gap_window_size_x)
        best = (np.inf, None, None, None)  # (F, f_lower, x, y)
        log_entries = []
        conv_flag = 0
        for _ in range(self.max_iter):
            x_onehot = np.array(
                [self.upper_cma.sampling() for _ in range(self.lambda_x)], dtype=int
            )
            self.x = onehot_to_binary(x_onehot)
            _, y_tilde = self.ura()
            self.upper_cma.update(x_onehot, self.f_upper_min)

            i_best = int(np.argmin(self.f_upper_min))
            if self.f_upper_min[i_best] < best[0]:
                best = (float(self.f_upper_min[i_best]), float(self.f_lower_min[i_best]),
                        self.x[i_best].copy(), y_tilde[i_best].copy())
            hist.append(float(self.f_upper_min.min()))

            log_entries.append({
                "lower_call_count": self.f_lower_calls,
                "upper_call_count": self.f_upper_calls,
                "grad_call_count": self.f_grad_calls,
                "f_lower_min": float(self.f_lower_min.min()),
                "f_upper_min": float(self.f_upper_min.min()),
                "f_best_so_far": best[0],
                "n_restarts": self.n_restarts,
                **{f"theta_max_{i}": float(self.upper_cma.theta[i].max()) for i in range(self.dim_x)},
                **{f"x_best_{i}": int(best[2][i]) for i in range(self.dim_x)},
                **self.fidelity_log,
            })
            if on_step is not None:
                on_step(len(log_entries), best[0], self.total_f_calls)

            if abs(self.f_upper_min.min() - self.true_upper_min) < self.gap_tolerance_x:
                conv_flag = 1
            elif len(hist) == hist.maxlen and np.ptp(hist) <= self.gap_tolerance_x:
                conv_flag = 2
            if self.total_f_calls >= self.max_f_calls:
                conv_flag = 5
            if conv_flag:
                if self.restart and conv_flag == 2 and self.n_restarts < self.max_restarts:
                    self.n_restarts += 1
                    self._reset_solvers()
                    hist.clear()
                    conv_flag = 0
                    continue
                break

        columns = ["lower_call_count", "upper_call_count", "grad_call_count", "f_lower_min",
                   "f_upper_min", "f_best_so_far", "n_restarts"]
        columns += [f"theta_max_{i}" for i in range(self.dim_x)]
        columns += [f"x_best_{i}" for i in range(self.dim_x)]
        if self.fidelity_oracle is not None:
            columns += FIDELITY_COLUMNS
        log_df = DataFrame(log_entries, columns=columns)
        return (best[0], best[1], self.f_upper_calls, self.f_lower_calls, best[2], best[3], log_df)
