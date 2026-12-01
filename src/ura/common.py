"""Helpers shared by the continuous (CMA-ES) and mixed-categorical (ASNG) URA solvers."""

import numpy as np

from .ddcma import DdCma


class MyDdCma(DdCma):
    def set_dynamic_parameters(
        self, init_matrix: np.ndarray, init_S: np.ndarray, init_sigma: float
    ) -> None:
        self.Z = np.array(init_matrix[0, :, :], copy=True)
        self.C = np.array(init_matrix[1, :, :], copy=True)
        self.B = np.array(init_matrix[2, :, :], copy=True)
        self.sqrtC = np.array(init_matrix[3, :, :], copy=True)
        self.invsqrtC = np.array(init_matrix[4, :, :], copy=True)
        self.S = np.array(init_S[:], copy=True)
        self.sigma = init_sigma


def mirror(z: np.ndarray, lbound: np.ndarray, ubound: np.ndarray) -> np.ndarray:
    """Mirroring constraint handling

    Parameters
    ----------
    z : np.ndarray (1D)
        solution vector to be mirrored. S
    lbound, ubound : np.ndarray (1D)
        lower and upper bound of the box constraint

    Returns
    -------
    np.ndarray (1D) : mirrored solution
    """

    width = ubound - lbound
    return ubound - np.abs(np.mod(z - lbound, 2 * width) - width)




class EarlyStopGuard:
    """Safeguards for URA's rank-stability early stopping (reviewer 2, comment 1).

    Replaces the loop condition ``while tau <= tau_thr`` of the URA rounds.  With
    the defaults (min_progress=0, refine_top=0, refine_all=False) it is exactly
    that condition, so the original behaviour is reproduced bit-for-bit.

    min_progress : int
        Do not accept a stable ranking (tau > tau_thr) while any still-active
        candidate (h[i] True) has been advanced for fewer than this many rounds.
        One round = up to ``cmax`` improvements (CMA-ES/ASNG/GD) or one
        optimizer call of up to ``cmax`` iterations (BFGS/L-BFGS).
    refine_top : int
        Once the ranking is accepted, keep advancing the lower level of the
        ``refine_top`` best-ranked candidates (those that drive the upper-level
        update) until each converges or hits ``max_iter_lower``; their values
        are then used in the final ranking.
    refine_all : bool
        Ignore the stability test for this call: every candidate runs to
        convergence (used every ``refine_every`` generations).
    """

    def __init__(self, n: int, tau_thr: float, min_progress: int = 0,
                 refine_top: int = 0, refine_all: bool = False) -> None:
        self.tau_thr = np.inf if refine_all else tau_thr
        self.min_progress = int(min_progress)
        self.refine_top = int(min(refine_top, n))
        self.rounds = np.zeros(n, dtype=int)
        self.mask = np.ones(n, dtype=bool)
        self.refining = False

    def keep_going(self, tau: float, h: np.ndarray, f_upper: np.ndarray) -> bool:
        if self.refining:
            return True  # ends once no masked candidate is active (checked by caller)
        if tau <= self.tau_thr:  # NaN-safe: identical to the original condition
            return True
        if self.min_progress > 0 and np.any(h & (self.rounds < self.min_progress)):
            return True
        if self.refine_top > 0:
            self.refining = True
            top = np.argsort(f_upper, kind="stable")[: self.refine_top]
            self.mask[:] = False
            self.mask[top] = True
            return True
        return False


# Named safeguard settings shared by all experiment drivers.  refine_top=-1 means
# "the mu candidates that receive positive weight" (CMA-ES: #positive recombination
# weights; ASNG: ceil(lambda/4)).
SAFEGUARD_PRESETS: dict[str, dict] = {
    "none": {},
    "prog3": {"min_lower_progress": 3},
    "prog10": {"min_lower_progress": 10},
    "top": {"refine_top": -1},
    "every5": {"refine_every": 5},
    "prog3_top": {"min_lower_progress": 3, "refine_top": -1},
}
