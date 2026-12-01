"""Cross-check the closed-form y*(x) of ura.fidelity_oracles numerically.

For random upper-level points x, minimize f_lower(x, .) with multi-start
L-BFGS-B inside the box and report how much better (if at all) the numerical
optimum is than the analytic one.  A positive "violation" means the analytic
y* is not optimal.
"""

import argparse

import numpy as np
from scipy.optimize import minimize

from ura.benchmarks import minmax as ff
from ura.benchmarks.minmax import WRA_FUNCTION_NAMES
from ura.benchmarks.smd import SMD_PROBLEMS
from ura.fidelity_oracles import minmax_oracle, smd_y_star


def numeric_min(f, yb, rng, n_starts):
    best = np.inf
    for _ in range(n_starts):
        y0 = rng.uniform(yb[0], yb[1])
        r = minimize(f, y0, method="L-BFGS-B", bounds=list(zip(yb[0], yb[1])))
        best = min(best, r.fun)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dim", type=int, default=6)
    ap.add_argument("--n-x", type=int, default=10)
    ap.add_argument("--n-starts", type=int, default=10)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    d = a.dim

    print(f"{'problem':8s} {'max violation':>14s} {'y* in box':>10s}")
    for P in SMD_PROBLEMS:
        p = P(d, d)
        viol, inbox = -np.inf, True
        for _ in range(a.n_x):
            x = rng.uniform(p.xu_bound[0], p.xu_bound[1])
            y = smd_y_star(p, x)
            inbox &= bool(np.all(y >= p.xl_bound[0] - 1e-12) and np.all(y <= p.xl_bound[1] + 1e-12))
            fa = p.f_lower(x, y)
            fn = numeric_min(lambda yy: p.f_lower(x, yy), p.xl_bound, rng, a.n_starts)
            viol = max(viol, fa - fn)
        print(f"{P.__name__:8s} {viol:14.3e} {str(inbox):>10s}")

    xb = np.array([[-3.0] * d, [3.0] * d])
    yb = np.array([[-3.0] * d, [3.0] * d])
    B = ff.setB(d, d, 1).setB()
    for name, attr in WRA_FUNCTION_NAMES.items():
        f = getattr(ff.minmaxf(B, yb[:, 0], xb[:, 0]), attr)
        oracle = minmax_oracle(name, f, B, yb)
        viol = -np.inf
        for _ in range(a.n_x):
            x = rng.uniform(xb[0], xb[1])
            fa = oracle(x)[1]  # = -max_y f
            fn = numeric_min(lambda yy: -f(x, yy), yb, rng, a.n_starts)
            viol = max(viol, fa - fn)
        print(f"{name:8s} {viol:14.3e} {'-':>10s}")


if __name__ == "__main__":
    main()
