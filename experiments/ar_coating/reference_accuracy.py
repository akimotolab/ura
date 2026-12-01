"""Compare lower-level reference strategies (multi-start L-BFGS-B vs. differential
evolution) for the AR-coating benchmark on a few material stacks."""
import time

import numpy as np
from scipy.optimize import differential_evolution, minimize
from scipy.stats import qmc

from ura.benchmarks.ar_coating import ARCoating

p = ARCoating(); N = p.n_layers; bnds = [(0, p.t_max)] * N
def fg(c):
    return lambda d: p.mean_reflectance_and_grad(c, d)
def ms(c, n, seed=1):
    best = np.inf
    for s in qmc.Sobol(N, scramble=True, seed=seed).random(n):
        r = minimize(fg(c), s * p.t_max, jac=True, method="L-BFGS-B", bounds=bnds)
        best = min(best, r.fun)
    return best
def de(c, seed):
    r = differential_evolution(lambda d: p.mean_reflectance(c, d), bnds, seed=seed, popsize=20,
                               maxiter=500, tol=1e-12, polish=False, init="sobol")
    r2 = minimize(fg(c), r.x, jac=True, method="L-BFGS-B", bounds=bnds)
    return min(r.fun, r2.fun)
stacks = [(0,0,0,0,0),(0,4,0,4,0),(0,3,4,1,2),(4,3,2,1,0),(0,2,3,2,0),(1,4,1,4,1)]
for c in stacks:
    c = np.array(c)
    t = time.time(); m = {n: ms(c, n) for n in (64, 256, 1024)}; tm = time.time() - t
    m2 = ms(c, 1024, seed=7)
    t = time.time(); d = [de(c, s) for s in range(3)]; td = (time.time() - t) / 3
    print(tuple(c), "MS64/256/1024:", [round(v, 4) for v in m.values()], f"MS1024(seed7) {m2:.4f}",
          f"| DE x3: {[round(v,4) for v in d]} ({td:.1f}s each; MS total {tm:.1f}s)", flush=True)
