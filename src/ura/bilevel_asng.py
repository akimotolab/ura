import csv
import os
import tempfile
import traceback
import warnings
from collections import deque
from typing import Callable, Optional

import numpy as np
from scipy.stats import kendalltau, rankdata
from tensorboardX import SummaryWriter

from .asng import AdaptiveSNG
from .common import EarlyStopGuard, MyDdCma, mirror  # noqa: F401  (re-exported)
from .ddcma import DdCma  # noqa: F401
from .ranking_fidelity import FIDELITY_COLUMNS, solver_fidelity


def onehot_to_binary(x_onehot: np.ndarray) -> np.ndarray:
    if x_onehot.ndim != 3:
        raise ValueError(f"Expected 3-d array, got {x_onehot.ndim}-d")
    return x_onehot.argmax(axis=-1)


class BilevelASNG:
    def __init__(
        self,
        # Objective function settings
        f_upper: Callable[[np.ndarray, np.ndarray], float],
        f_lower: Optional[Callable[[np.ndarray, np.ndarray], float]],
        dim_x: int,
        dim_y: int,
        yb: Optional[np.ndarray],
        flg_y_bounded: bool = True,
        random_seed: int = 42,
        mode: str = "bilevel",
        # True upper-level fn
        true_upper_min: float = 0.0,
        # Population sizes
        lambda_x: Optional[int] = None,
        lambda_y: Optional[int] = None,
        # Outer solver settings
        alpha: float = 1.5,
        delta_init: float = 1.0,
        Delta_max: float = np.inf,
        init_theta: Optional[np.ndarray] = None,
        # Inner solver settings
        Vymin: float = 1e-4,
        Cymax: float = 1e7,
        Tmin: int = 10,
        # WRA settings
        cmax: int = 1,
        tau_thr: float = 0.7,
        pn: float = 0.05,
        pp: float = 0.4,
        p_thr: float = 0.1,
        n_omega: Optional[int] = None,
        k_selection_method: str = "greedy",
        boltzmann_betamax: float = 20.0,
        boltzmann_tmax: int = 20,
        # Termination conditions
        gap_tolerance_x: float = 1e-6,
        gap_tolerance_y: float = 1e-6,
        gap_window_size_x: int = 60,
        gap_window_size_y: int = 20,
        max_f_calls: int = 10000000,
        max_iter: int = 10000000,
        max_iter_lower: int = 50,
        restart: bool = True,
        max_restarts: int = 20,
        # For ablation study
        reset_all: bool = False,
        # Number of categories per categorical variable (2 = binary)
        cat_k: int = 2,
        # Ranking-fidelity diagnostics (measurement only; never counted as FEs)
        fidelity_oracle=None,
        # Early-stopping safeguards (defaults reproduce plain URA exactly)
        min_lower_progress: int = 0,
        refine_top: int = 0,
        refine_every: int = 0,
    ) -> None:
        if mode not in ("bilevel", "equal", "minmax"):
            raise ValueError(f"mode must be 'bilevel', 'equal', or 'minmax', got '{mode}'")
        self.mode = mode

        self.f_upper = f_upper
        if mode in ("equal", "minmax"):
            self._f_lower_fn = None
        else:
            if f_lower is None:
                raise ValueError("f_lower must be provided when mode='bilevel'")
            self._f_lower_fn = f_lower

        self.dim_x = dim_x
        self.dim_y = dim_y

        self.yb = yb
        if self.yb is None:
            if flg_y_bounded:
                raise ValueError(
                    "The bounds `ys` must be specified if `flg_y_bounded` is enabled."
                )

        self.flg_y_bounded = flg_y_bounded

        self.lambda_x = lambda_x if lambda_x is not None else 2
        self.lambda_y = lambda_y if lambda_y is not None else 4 + int(3 * np.log(self.dim_y))
        self.n_omega = n_omega if n_omega is not None else 3 * self.lambda_x

        self.reset_all = reset_all
        self.fidelity_oracle = fidelity_oracle
        self.min_lower_progress = min_lower_progress
        self.refine_top = refine_top
        self.refine_every = refine_every
        self._ura_calls = 0
        self.fidelity_log: dict = {}
        self._n_rounds = 0
        self.cat_k = cat_k
        self.true_upper_min = true_upper_min

        # Outer solver settings
        self.alpha = alpha
        self.delta_init = delta_init
        self.Delta_max = Delta_max
        self.init_theta = init_theta

        # Inner solver settings
        self.cmax = cmax
        self.Vymin = Vymin
        self.Cymax = Cymax
        self.Tmin = Tmin

        self.tau_thr = tau_thr

        self.p = np.ones(self.n_omega)
        self.pp = pp
        self.pn = pn
        self.p_thr = p_thr
        if k_selection_method not in ("greedy", "boltzmann"):
            raise ValueError(
                f"k_selection_method must be 'greedy' or 'boltzmann', "
                f"got '{k_selection_method}'"
            )
        self.k_selection_method = k_selection_method
        self.boltzmann_betamax = boltzmann_betamax
        self.boltzmann_tmax = boltzmann_tmax
        self.upper_iter = 0  # Track current upper-level iteration for boltzmann annealing
        self.rng = np.random.default_rng(random_seed)

        # a population of lambda_x binary vectors, each with length dim_x
        self.x = np.zeros((self.lambda_x, self.dim_x), dtype=int)
        self.upper_asng = self._init_upper_asng()

        # Initialize lower solver parameters
        (
            self.y,
            self.y_mean,
            self.D_y,
            self.init_matrix,
            self.init_S,
            self.init_sigma,
        ) = self._init_bulk_lower_parameters()

        # For use in URA
        self.f_upper_min = np.empty(self.lambda_x, dtype=float)
        self.f_lower_min = np.empty(self.lambda_x, dtype=float)
        self.k_min = np.empty(self.lambda_x, dtype=int)

        # Function call counters (internal)
        self._f_calls = 0
        self._f_upper_calls = 0
        self._f_lower_calls = 0
        self.omega_selection_counts = np.zeros(self.n_omega, dtype=int)

        self.current_cma_idx = 0

        # Termination conditions
        self.gap_tolerance_x = gap_tolerance_x
        self.gap_tolerance_y = gap_tolerance_y
        self.gap_window_size_x = gap_window_size_x
        self.gap_window_size_y = gap_window_size_y
        self.max_f_calls = max_f_calls
        self.max_iter = max_iter
        self.max_iter_lower = max_iter_lower
        self.restart = restart
        self.max_restarts = max_restarts
        self.n_restarts = 0

    @property
    def _uses_single_counter(self) -> bool:
        return self.mode in ("equal", "minmax")

    @property
    def f_upper_calls(self) -> int:
        return self._f_calls if self._uses_single_counter else self._f_upper_calls

    @property
    def f_lower_calls(self) -> int:
        return self._f_calls if self._uses_single_counter else self._f_lower_calls

    @property
    def f_total_calls(self) -> int:
        if self._uses_single_counter:
            return self._f_calls
        return self._f_upper_calls + self._f_lower_calls

    def increment_upper(self, n: int = 1) -> None:
        if self._uses_single_counter:
            self._f_calls += n
        else:
            self._f_upper_calls += n

    def increment_lower(self, n: int = 1) -> None:
        if self._uses_single_counter:
            self._f_calls += n
        else:
            self._f_lower_calls += n

    def eval_lower(self, x: np.ndarray, y: np.ndarray) -> float:
        if self.mode == "equal":
            return self.f_upper(x, y)
        elif self.mode == "minmax":
            return -self.f_upper(x, y)
        else:
            return self._f_lower_fn(x, y)

    def _init_bulk_lower_parameters(
        self,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        if self.yb is not None:
            delta_y = self.yb[1] - self.yb[0]
            y_mean = self.rng.random((self.n_omega, self.dim_y)) * delta_y + self.yb[0]
            D_y = np.repeat((delta_y / 4)[np.newaxis], self.n_omega, axis=0)
            yz = self.rng.standard_normal((self.n_omega, self.dim_y))
            y = np.clip(y_mean + yz * D_y, self.yb[0], self.yb[1])
        else:
            y_mean = np.zeros((self.n_omega, self.dim_y))
            D_y = np.ones((self.n_omega, self.dim_y))
            y = self.rng.standard_normal((self.n_omega, self.dim_y))

        # Inner solver dynamic parameters
        template = np.zeros((5, self.dim_y, self.dim_y))
        template[1:] = np.eye(self.dim_y)  # Set indices 1-4 to identity matrices
        init_matrix = np.repeat(template[np.newaxis], self.n_omega, axis=0)
        init_S = np.ones((self.n_omega, self.dim_y))
        init_sigma = np.ones(self.n_omega)

        return y, y_mean, D_y, init_matrix, init_S, init_sigma

    def _get_init_dp(self):
        """Initialize dynamic parameters for the inner CMA-ES configuration."""
        init_matrix = np.zeros((5, self.dim_y, self.dim_y))  # Z is initialized as zeros
        init_matrix[1:] = np.tile(np.eye(self.dim_y), (4, 1, 1))  # C, B, sqrtC, invsqrtC
        return (
            init_matrix,
            np.ones(self.dim_y),
            1.0,
        )  # (init_matrix, init_S, init_sigma)

    def _reset_y(self, j: int) -> None:
        # Initialize dynamic parameters
        self.init_matrix[j], self.init_S[j], self.init_sigma[j] = self._get_init_dp()
        if self.yb is not None:
            self.y_mean[j] = self.rng.uniform(low=self.yb[0], high=self.yb[1], size=self.dim_y)
            self.D_y[j] = (self.yb[1] - self.yb[0]) / 4
            self.y[j] = np.clip(
                self.y_mean[j] + self.D_y[j] * self.rng.standard_normal(self.dim_y),
                self.yb[0],
                self.yb[1],
            )
        else:
            self.y_mean[j] = np.zeros(self.dim_y)
            self.D_y[j] = np.ones(self.dim_y)
            self.y[j] = self.rng.standard_normal(self.dim_y)
        self.p[j] = 1.0

    def _init_upper_asng(self) -> AdaptiveSNG:
        return AdaptiveSNG(
            np.full(self.dim_x, self.cat_k),
            alpha=self.alpha,
            delta_init=self.delta_init,
            lam=self.lambda_x,
            Delta_max=self.Delta_max,
            init_theta=self.init_theta,
            random_seed=self.rng.integers(999999),
        )

    def _reset_solvers(self) -> None:
        (
            self.y,
            self.y_mean,
            self.D_y,
            self.init_matrix,
            self.init_S,
            self.init_sigma,
        ) = self._init_bulk_lower_parameters()
        self.upper_asng = self._init_upper_asng()
        self.upper_iter = 0

    def ura(
        self, tb_writer: Optional[SummaryWriter] = None, tb_log_lower: bool = True
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        # Identify unique x values to avoid redundant URA runs
        unique_x, inverse_indices = np.unique(self.x, axis=0, return_inverse=True)
        n_unique = len(unique_x)

        # Evaluate f_lower only for unique x values
        fx_arr_unique = np.array([[self.eval_lower(x, y) for y in self.y] for x in unique_x])
        self.increment_lower(n_unique * self.n_omega)

        # Map back to full lambda_x size for k_min (needed for omega selection counts)
        fx_arr = fx_arr_unique[inverse_indices]

        if self.k_selection_method == "greedy":
            self.k_min = np.argmin(fx_arr, axis=1)  # (lambda_x,)
        else:
            # Boltzmann selection with annealing
            # beta(t) = betamax * t / (tmax - 1)
            # probability proportional to exp(-beta * (rank - 1)/(n_omega - 1))
            if self.boltzmann_tmax > 1:
                beta = self.boltzmann_betamax * self.upper_iter / (self.boltzmann_tmax - 1)
            else:
                beta = self.boltzmann_betamax
            beta = min(beta, self.boltzmann_betamax)  # Clamp to betamax

            k_min = np.empty(self.lambda_x, dtype=int)
            for i in range(self.lambda_x):
                # rankdata returns 1-indexed ranks
                ranks = rankdata(fx_arr[i], method="average")
                # Normalize rank to [0, 1] range: (rank - 1)/(n_omega - 1)
                if self.n_omega > 1:
                    normalized_ranks = (ranks - 1) / (self.n_omega - 1)
                else:
                    normalized_ranks = np.zeros_like(ranks)
                # Boltzmann weights: exp(-beta * normalized_rank)
                weights = np.exp(-beta * normalized_ranks)
                probs = weights / weights.sum()
                k_min[i] = self.rng.choice(self.n_omega, p=probs)
            self.k_min = k_min

        # Min f_lower for each omega across all x (for logging non-selected omegas)
        warmstart_min_fy = np.min(fx_arr, axis=0)  # (n_omega,)

        # k_min for unique x values only (used for CMA initialization)
        k_min_unique = np.argmin(fx_arr_unique, axis=1)

        lower_histories_unique = [[] for _ in range(n_unique)]
        start_calls = self.f_total_calls

        prev_f_lower_min_unique = np.min(fx_arr_unique, axis=1)
        if self.mode == "equal":
            prev_f_upper_min_unique = prev_f_lower_min_unique.copy()
        elif self.mode == "minmax":
            prev_f_upper_min_unique = -prev_f_lower_min_unique
        else:
            prev_f_upper_min_unique = np.array(
                [self.f_upper(x, y) for x, y in zip(unique_x, self.y[k_min_unique])]
            )
            self.increment_upper(n_unique)

        f_lower_min_unique = prev_f_lower_min_unique.copy()
        f_upper_min_unique = prev_f_upper_min_unique.copy()

        # For tau computation, use full lambda_x arrays to avoid small sample issues
        prev_f_upper_min = prev_f_upper_min_unique[inverse_indices]

        # *_tilde arrays for unique x values only
        y_tilde_unique = self.y[k_min_unique]
        y_mean_tilde_unique = self.y_mean[k_min_unique]
        D_y_tilde_unique = self.D_y[k_min_unique]
        init_matrix_tilde_unique = self.init_matrix[k_min_unique]
        init_S_tilde_unique = self.init_S[k_min_unique]
        init_sigma_tilde_unique = self.init_sigma[k_min_unique]

        cma_instances = [
            MyDdCma(
                y_mean_tilde_unique[i],
                D_y_tilde_unique[i],
                self.lambda_y,
                random_seed=self.rng.integers(999999),
            )
            for i in range(n_unique)
        ]
        for i in range(n_unique):
            cma_instances[i].set_dynamic_parameters(
                init_matrix_tilde_unique[i],
                init_S_tilde_unique[i],
                init_sigma_tilde_unique[i],
            )

        # Early stopping strategy (for unique x only)
        h = np.ones(n_unique, dtype=bool)
        update_n = np.zeros(n_unique)
        cma_iter_count = np.zeros(n_unique)

        self._n_rounds = 0
        self._ura_calls += 1
        guard = EarlyStopGuard(
            n_unique, self.tau_thr, self.min_lower_progress,
            int(np.ceil(0.25 * self.lambda_x)) if self.refine_top < 0 else self.refine_top,
            refine_all=self.refine_every > 0 and self._ura_calls % self.refine_every == 0,
        )
        tau = -1.0

        while guard.keep_going(tau, h, f_upper_min_unique):
            self._n_rounds += 1
            if not (h & guard.mask).any():
                break
            for i in range(n_unique):
                if not h[i] or not guard.mask[i]:
                    continue
                guard.rounds[i] += 1
                lower_cma = cma_instances[i]
                orig_D_y = lower_cma.D.copy()
                orig_matrix = np.stack(
                    [
                        lower_cma.Z,
                        lower_cma.C,
                        lower_cma.B,
                        lower_cma.sqrtC,
                        lower_cma.invsqrtC,
                    ]
                )  # np.stack makes a copy
                orig_S = lower_cma.S.copy()
                orig_sigma = lower_cma.sigma

                current_f_lower_min = prev_f_lower_min_unique[i]
                current_f_upper_min = prev_f_upper_min_unique[i]

                update_n[i] += 1
                c = 0
                self.current_cma_idx = i

                hist = deque(maxlen=self.gap_window_size_y)

                last_min_fy = None  # Track for reuse in 'equal' mode
                while cma_iter_count[i] < self.max_iter_lower and c < self.cmax:
                    try:
                        urax, uray, uraz = lower_cma.sample()
                        mirrored_y = (
                            mirror(urax, self.yb[0], self.yb[1])
                            if self.flg_y_bounded
                            else urax.copy()
                        )
                        fy = np.array([self.eval_lower(unique_x[i], y) for y in mirrored_y])
                        self.increment_lower(lower_cma.lam)

                        min_fy = np.min(fy)
                        hist.append(min_fy)
                        if len(hist) >= self.gap_window_size_y:
                            gap = np.ptp(hist)
                            if gap < self.gap_tolerance_y:
                                break

                        if min_fy <= current_f_lower_min:
                            yid = np.argmin(fy)
                            y_tilde_unique[i] = mirrored_y[yid]
                            current_f_lower_min = min_fy
                            last_min_fy = min_fy  # Save for potential reuse
                            c += 1

                        lower_cma.update(np.argsort(fy), urax, uray, uraz)
                        cma_iter_count[i] += 1

                        # numerical stability
                        log_det_D = np.sum(np.log(lower_cma.D))
                        lower_cma.D /= np.exp(log_det_D / len(lower_cma.D))
                        lower_cma.sigma *= np.exp(log_det_D / len(lower_cma.D))

                        # Record history for TensorBoard
                        lower_histories_unique[i].append(
                            {
                                "step": self.f_total_calls,
                                "xmean": lower_cma.xmean.copy(),
                                "sqrt_Cii": np.sqrt(np.diag(lower_cma.C)),
                                "S": lower_cma.S.copy(),
                                "sigma": lower_cma.sigma,
                                "min_fy": min_fy,
                            }
                        )
                    except Exception:
                        warnings.warn(
                            f"Caught exception (numerical?)\n{traceback.format_exc()}",
                            UserWarning,
                        )
                        h[i] = False
                        break

                    if lower_cma.S.max() / lower_cma.S.min() > self.Cymax:
                        h[i] = False
                        lower_cma.set_dynamic_parameters(orig_matrix, orig_S, orig_sigma)
                        lower_cma.D = orig_D_y
                        break

                    if self.yb is not None:
                        lower_cma.D = np.minimum(
                            lower_cma.D, (self.yb[1] - self.yb[0]) / 4 / lower_cma.sigma
                        )
                    else:
                        lower_cma.D = np.minimum(lower_cma.D, 2 / lower_cma.sigma)

                    if (
                        lower_cma.coordinate_std.max() < self.Vymin
                        and cma_iter_count[i] >= self.Tmin
                    ):
                        lower_cma.D = np.maximum(lower_cma.D, self.Vymin / lower_cma.sigma)
                        h[i] = False
                        break

                if cma_iter_count[i] >= self.max_iter_lower:
                    h[i] = False

                if c >= 1:
                    if self.mode == "equal":
                        current_f_upper_min = last_min_fy
                    elif self.mode == "minmax":
                        current_f_upper_min = -last_min_fy
                    else:
                        current_f_upper_min = self.f_upper(unique_x[i], mirrored_y[yid])
                        self.increment_upper()

                f_lower_min_unique[i] = current_f_lower_min
                f_upper_min_unique[i] = current_f_upper_min

            # Compute tau wrt the upper function
            f_upper_min_full = f_upper_min_unique[inverse_indices]
            tau, _ = kendalltau(f_upper_min_full, prev_f_upper_min)
            prev_f_lower_min_unique = f_lower_min_unique.copy()
            prev_f_upper_min_unique = f_upper_min_unique.copy()
            prev_f_upper_min = f_upper_min_full.copy()

        # Map results back to full lambda_x size
        self.f_lower_min = f_lower_min_unique[inverse_indices]
        self.f_upper_min = f_upper_min_unique[inverse_indices]

        for i in range(n_unique):
            lower_cma = cma_instances[i]
            y_mean_tilde_unique[i] = lower_cma.xmean
            D_y_tilde_unique[i] = lower_cma.D
            init_matrix_tilde_unique[i] = np.stack(
                [
                    lower_cma.Z,
                    lower_cma.C,
                    lower_cma.B,
                    lower_cma.sqrtC,
                    lower_cma.invsqrtC,
                ]
            )
            init_S_tilde_unique[i] = lower_cma.S
            init_sigma_tilde_unique[i] = lower_cma.sigma

        # Map tilde arrays back to full lambda_x size
        y_tilde = y_tilde_unique[inverse_indices]
        y_mean_tilde = y_mean_tilde_unique[inverse_indices]
        D_y_tilde = D_y_tilde_unique[inverse_indices]
        init_matrix_tilde = init_matrix_tilde_unique[inverse_indices]
        init_S_tilde = init_S_tilde_unique[inverse_indices]
        init_sigma_tilde = init_sigma_tilde_unique[inverse_indices]

        # Map lower_histories back to full lambda_x size
        lower_histories = [
            lower_histories_unique[inverse_indices[i]] for i in range(self.lambda_x)
        ]

        k_min_set = np.unique(self.k_min)
        for idx in k_min_set:
            self.p[idx] = np.clip(self.p[idx] + self.pp, 0, 1)
            mask = self.k_min == idx
            f_upper_min_subset = self.f_upper_min[mask]
            min_subset_idx = np.argmin(f_upper_min_subset)
            true_idx = np.where(mask)[0][min_subset_idx]

            self.y[idx] = y_tilde[true_idx]
            self.y_mean[idx] = y_mean_tilde[true_idx]
            self.init_matrix[idx] = init_matrix_tilde[true_idx]
            self.init_S[idx] = init_S_tilde[true_idx]
            self.init_sigma[idx] = init_sigma_tilde[true_idx]
            self.D_y[idx] = D_y_tilde[true_idx]

            # Write lower-level history for the winning x to TensorBoard
            if tb_writer is not None and tb_log_lower:
                for record in lower_histories[true_idx]:
                    step = record["step"]
                    tb_writer.add_scalars(
                        f"lower_{idx}/xmean",
                        {f"dim_{d}": record["xmean"][d] for d in range(self.dim_y)},
                        step,
                    )
                    tb_writer.add_scalars(
                        f"lower_{idx}/sqrt_Cii",
                        {f"dim_{d}": record["sqrt_Cii"][d] for d in range(self.dim_y)},
                        step,
                    )
                    tb_writer.add_scalars(
                        f"lower_{idx}/S",
                        {f"dim_{d}": record["S"][d] for d in range(self.dim_y)},
                        step,
                    )
                    tb_writer.add_scalar(f"lower_{idx}/sigma", record["sigma"], step)
                    tb_writer.add_scalar(f"lower_{idx}/min_fy", record["min_fy"], step)
                tb_writer.flush()

        non_min_idxs = np.setdiff1d(np.arange(self.n_omega), k_min_set)

        # Log non-selected omegas: two points with same values (before and after)
        if tb_writer is not None and tb_log_lower:
            end_calls = self.f_total_calls
            for idx in non_min_idxs:
                for step in (start_calls, end_calls):
                    tb_writer.add_scalars(
                        f"lower_{idx}/xmean",
                        {f"dim_{d}": self.y_mean[idx][d] for d in range(self.dim_y)},
                        step,
                    )
                    tb_writer.add_scalars(
                        f"lower_{idx}/sqrt_Cii",
                        {
                            f"dim_{d}": np.sqrt(self.init_matrix[idx][1][d, d])
                            for d in range(self.dim_y)
                        },
                        step,
                    )
                    tb_writer.add_scalars(
                        f"lower_{idx}/S",
                        {f"dim_{d}": self.init_S[idx][d] for d in range(self.dim_y)},
                        step,
                    )
                    tb_writer.add_scalar(f"lower_{idx}/sigma", self.init_sigma[idx], step)
                    tb_writer.add_scalar(f"lower_{idx}/min_fy", warmstart_min_fy[idx], step)
            tb_writer.flush()

        self.p[non_min_idxs] -= self.pn
        reset_mask = self.p[non_min_idxs] <= self.p_thr
        for k in non_min_idxs[reset_mask]:
            self._reset_y(k)

        if self.reset_all:
            for k in range(self.n_omega):
                self._reset_y(k)

        self.fidelity_log = solver_fidelity(self, int(np.ceil(0.25 * self.lambda_x)), int(np.ceil(0.25 * self.lambda_x)))
        rankings = np.argsort(self.f_upper_min)
        return rankings, y_tilde, warmstart_min_fy

    def optimize(
        self,
        log_file_path: Optional[str] = None,
        tensorboard_log_dir: Optional[str] = None,
        tb_log_level: str = "upper",
    ) -> tuple[float, float, int, int, np.ndarray, np.ndarray]:
        """Run the bilevel optimization.

        Parameters
        ----------
        log_file_path : str, optional
            Path to save CSV log file. If None, a temporary file is created and deleted.
        tensorboard_log_dir : str, optional
            Directory for TensorBoard logs. If None, TensorBoard logging is disabled.
        tb_log_level : str, optional
            TensorBoard logging level: "upper" logs only upper-level metrics,
            "full" logs both upper and lower-level metrics. Default is "upper".
        """
        tb_log_lower = tb_log_level == "full"
        f_upper_hist = deque(maxlen=self.gap_window_size_x)
        f_lower_hist = deque(maxlen=self.gap_window_size_x)
        conv_flag = 0

        tb_writer = SummaryWriter(tensorboard_log_dir) if tensorboard_log_dir else None

        if log_file_path is None:
            log_file = tempfile.NamedTemporaryFile(
                mode="w", delete=False, newline="", suffix=".csv"
            )
        else:
            log_file = open(log_file_path, "w", newline="")
        log_columns = [
            "lower_call_count",
            "upper_call_count",
            "f_lower_min",
            "f_upper_min",
            "delta",
            "eps",
            "gamma",
            "s_dot_s",
            "conv_flag",
        ]
        log_columns += [f"theta_{i}" for i in range(self.dim_x)]
        log_columns += [f"f_lower_min_{i}" for i in range(self.lambda_x)]
        log_columns += [f"f_upper_min_{i}" for i in range(self.lambda_x)]
        log_columns += [f"x_best_{i}" for i in range(self.dim_x)]
        log_columns += [f"y_best_{i}" for i in range(self.dim_y)]
        if self.fidelity_oracle is not None:
            log_columns += FIDELITY_COLUMNS

        log_writer = csv.DictWriter(log_file, fieldnames=log_columns)
        log_writer.writeheader()

        nominal_x: list[np.ndarray] = []
        nominal_y: list[np.ndarray] = []

        for iteration in range(self.max_iter):
            x_onehot = np.array(
                [self.upper_asng.sampling() for _ in range(self.lambda_x)], dtype=int
            )
            self.x = onehot_to_binary(x_onehot)

            rankings, y_tilde, warmstart_min_fy = self.ura(
                tb_writer=tb_writer, tb_log_lower=tb_log_lower
            )
            self.upper_iter += 1

            # Update omega selection counts
            for k in self.k_min:
                self.omega_selection_counts[k] += 1

            self.upper_asng.update(x_onehot, self.f_upper_min)

            f_upper_hist.append(np.min(self.f_upper_min))
            f_lower_hist.append(np.min(self.f_lower_min))

            if np.abs(self.f_upper_min.min() - self.true_upper_min) < self.gap_tolerance_x:
                conv_flag = 1
            if len(f_upper_hist) >= self.gap_window_size_x:
                gap = np.ptp(f_upper_hist)
                if gap <= self.gap_tolerance_x:
                    conv_flag = 2  # gap tolerance
            if self.f_total_calls >= self.max_f_calls:
                conv_flag = 5

            x_best = self.x[self.f_upper_min.argmin()]
            y_best = y_tilde[self.f_upper_min.argmin()]

            x, y = self.x.copy(), self.y.copy()

            entry = {
                "lower_call_count": self.f_lower_calls,
                "upper_call_count": self.f_upper_calls,
                "f_lower_min": self.f_lower_min.min(),
                "f_upper_min": self.f_upper_min.min(),
                "delta": self.upper_asng.delta,
                "eps": self.upper_asng.eps,
                "gamma": self.upper_asng.gamma,
                "s_dot_s": np.dot(self.upper_asng.s, self.upper_asng.s),
                **{f"theta_{i}": self.upper_asng.theta[i, 1] for i in range(self.dim_x)},
                **{f"f_lower_min_{i}": self.f_lower_min[i] for i in range(self.lambda_x)},
                **{f"f_upper_min_{i}": self.f_upper_min[i] for i in range(self.lambda_x)},
                **{f"x_best_{i}": x_best[i] for i in range(self.dim_x)},
                **{f"y_best_{i}": y_best[i] for i in range(self.dim_y)},
                "conv_flag": conv_flag,
            }
            entry.update(self.fidelity_log)
            log_writer.writerow(entry)

            # TensorBoard logging
            if tb_writer is not None:
                tb_writer.add_scalar("calls/lower", self.f_lower_calls, iteration)
                tb_writer.add_scalar("calls/upper", self.f_upper_calls, iteration)
                tb_writer.add_scalar("calls/total", self.f_total_calls, iteration)
                best_idx = self.f_upper_min.argmin()
                tb_writer.add_scalar("asng/f_upper_min", self.f_upper_min[best_idx], iteration)
                tb_writer.add_scalar("asng/f_lower_min", self.f_lower_min[best_idx], iteration)
                tb_writer.add_scalar("asng/delta", self.upper_asng.delta, iteration)
                tb_writer.add_scalar("asng/eps", self.upper_asng.eps, iteration)
                tb_writer.add_scalar("asng/gamma", self.upper_asng.gamma, iteration)
                tb_writer.add_scalar(
                    "asng/s_dot_s",
                    np.dot(self.upper_asng.s, self.upper_asng.s),
                    iteration,
                )
                tb_writer.add_scalars(
                    "asng/theta",
                    {f"dim_{i}": self.upper_asng.theta[i, 1] for i in range(self.dim_x)},
                    iteration,
                )
                tb_writer.add_scalars(
                    "asng/omega_selection_counts",
                    {f"{k}": self.omega_selection_counts[k] for k in range(self.n_omega)},
                    iteration,
                )
                tb_writer.add_scalars(
                    "asng/warmstart_fy",
                    {f"{k}": warmstart_min_fy[k] for k in range(self.n_omega)},
                    iteration,
                )
                for k in range(self.n_omega):
                    tb_writer.add_scalars(
                        f"asng/ymean_{k}",
                        {f"dim_{d}": self.y_mean[k][d] for d in range(self.dim_y)},
                        iteration,
                    )
                tb_writer.flush()

            if conv_flag:
                nominal_x.extend(x)
                nominal_y.extend(y)
                self._reset_solvers()
                if self.restart and conv_flag not in (1, 5, 6):
                    if self.n_restarts < self.max_restarts:
                        conv_flag = 0
                        self.n_restarts += 1
                    else:
                        break
                else:
                    break

        nominal_x.extend(x)
        nominal_y.extend(y)

        log_file.close()
        if log_file_path is None:
            os.unlink(log_file.name)

        if tb_writer is not None:
            tb_writer.close()

        f_lower_arr = np.array([[self.eval_lower(x, y) for y in nominal_y] for x in nominal_x])
        self.increment_lower(len(nominal_x) * len(nominal_y))
        idx_y_arr = f_lower_arr.argmin(axis=1)

        if self.mode == "equal":
            f_upper_arr = np.array([f_lower_arr[i, k] for i, k in enumerate(idx_y_arr)])
        elif self.mode == "minmax":
            f_upper_arr = np.array([-f_lower_arr[i, k] for i, k in enumerate(idx_y_arr)])
        else:
            f_upper_arr = np.array(
                [self.f_upper(x, nominal_y[k]) for x, k in zip(nominal_x, idx_y_arr)]
            )
            self.increment_upper(len(nominal_x))

        idx_x = f_upper_arr.argmin()
        idx_y = idx_y_arr[idx_x]
        x_min, y_min = nominal_x[idx_x], nominal_y[idx_y]

        f_upper_min: float = f_upper_arr[idx_x]
        if self.mode == "equal":
            f_lower_min: float = f_upper_min
        elif self.mode == "minmax":
            f_lower_min: float = -f_upper_min
        else:
            f_lower_min: float = self.eval_lower(x_min, y_min)
            self.increment_lower()

        if self.mode == "equal":
            f_upper_best: float = self.f_upper(x_best, y_best)
            self.increment_lower()
            f_lower_best: float = f_upper_best
        elif self.mode == "minmax":
            f_upper_best: float = self.f_upper(x_best, y_best)
            self.increment_lower()
            f_lower_best: float = -f_upper_best
        else:
            f_upper_best: float = self.f_upper(x_best, y_best)
            self.increment_upper()
            f_lower_best: float = self.eval_lower(x_best, y_best)
            self.increment_lower()

        if np.abs(f_upper_best - self.true_upper_min) < np.abs(f_upper_min - self.true_upper_min):
            f_upper_min = f_upper_best
            f_lower_min = f_lower_best
            x_min, y_min = x_best, y_best

        return (
            f_upper_min,
            f_lower_min,
            self.f_upper_calls,
            self.f_lower_calls,
            x_min,
            y_min,
        )
