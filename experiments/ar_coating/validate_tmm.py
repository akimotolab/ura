"""Cross-check ura.benchmarks.ar_coating.reflectance against PyMoosh.

Run with PyMoosh available, e.g.  uv run --with pymoosh python validate_tmm.py
Random stacks, constant (per-wavelength) indices, s and p, several angles.
"""
import numpy as np
import PyMoosh as pm

from ura.benchmarks.ar_coating import ARCoating, reflectance

rng = np.random.default_rng(0)
p = ARCoating(n_layers=6)
worst = 0.0
for trial in range(30):
    c = rng.integers(0, p.K, p.n_layers)
    d = rng.uniform(0, p.t_max, p.n_layers)
    for wl_i in rng.integers(0, len(p._wl), 3):
        wl = p._wl[wl_i]
        n = p._n_mat[c][:, wl_i]
        for ang in (0.0, 35.0, 70.0):
            mine = reflectance(n[:, None], d, np.array([p._n_sub[wl_i]]), np.array([wl]), (ang,))[0, 0]
            Rs = []
            for pol in (0, 1):
                mats = [1.0] + [float(v) ** 2 for v in n] + [float(p._n_sub[wl_i]) ** 2]
                st = pm.Structure(mats, list(range(len(mats))), [0.0, *d, 0.0], verbose=False)
                _, _, R, _ = pm.coefficient(st, wl, ang * np.pi / 180, pol)
                Rs.append(R)
            worst = max(worst, abs(mine - np.mean(Rs)))
print(f"max |R_ours - R_PyMoosh| over 270 cases: {worst:.2e}")
assert worst < 1e-10
