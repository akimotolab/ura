"""Broadband anti-reflective (AR) multilayer coating benchmark (mixed-categorical).

Design an N-layer thin-film stack on a substrate that minimizes the mean
reflectance over a wavelength band.  Each layer has

* a categorical variable: its material, one of K candidate dielectrics, and
* a continuous variable: its physical thickness in [0, t_max] nm.

A zero thickness removes a layer, so the number of layers is effectively free
and the only constraints are box constraints.  The optimal thicknesses depend
strongly on which materials are stacked (interference), which is exactly the
categorical-continuous interaction URA's bilevel decomposition targets.  For a
fixed material stack the thickness landscape is smooth but multimodal.

Optics: standard characteristic-matrix (transfer-matrix) method for lossless,
isotropic, homogeneous layers (Macleod, *Thin-Film Optical Filters*, ch. 2),
vectorized over wavelengths/angles; unpolarized light averages s and p.
It is cross-checked against PyMoosh in experiments/ar_coating/validate_tmm.py.

Dispersion models (Sellmeier, lambda in micrometres, n^2 = A + sum B_i l^2/(l^2 - C_i)):
  SiO2  - Malitson (1965), fused silica
  Al2O3 - Malitson & Dodge (1972), ordinary ray
  MgF2  - Dodge (1984), ordinary ray
  Si3N4 - Luke et al. (2015)
  TiO2  - DeVore (1951), rutile ordinary ray (single-term form)
  ZnS   - Debenham (1984)
  BK7   - Schott catalogue (substrate)
These are bulk-crystal / bulk-glass models; real sputtered films differ
somewhat, which does not matter for a benchmark but should be stated.

Interfaces
----------
* ``ARCoating.f(c_idx, y)``      : category indices (N,) and raw continuous y (N,)
* ``ar_coating_from_index``       : same, as a module-level function (BilevelASNG)
* ``ar_coating_from_onehot``      : flattened one-hot c (N*K,) and x (CatCMA/ICatCMA)
The raw continuous variable is mapped to a thickness by mirroring into [0, 1]
and scaling by ``t_max``, so unbounded optimizers can be used unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# ------------------------------------------------------------------ materials
# name: (A, [(B_i, C_i), ...])  with C_i in um^2
SELLMEIER = {
    "MgF2": (1.0, [(0.48755108, 0.04338408**2), (0.39875031, 0.09461442**2),
                   (2.3120353, 23.793604**2)]),
    "SiO2": (1.0, [(0.6961663, 0.0684043**2), (0.4079426, 0.1162414**2),
                   (0.8974794, 9.896161**2)]),
    "Al2O3": (1.0, [(1.4313493, 0.0726631**2), (0.65054713, 0.1193242**2),
                    (5.3414021, 18.028251**2)]),
    "Si3N4": (1.0, [(3.0249, 0.1353406**2), (40314.0, 1239.842**2)]),
    # DeVore: n^2 = 5.913 + 0.2441 / (l^2 - 0.0803)
    "TiO2": (5.913, [(0.2441, 0.0803)]),  # written as B / (l^2 - C): see _index
    "ZnS": (8.393, [(0.14383, 0.2421**2), (4430.99, 36.71**2)]),  # B / (l^2 - C)
    "BK7": (1.0, [(1.03961212, 0.00600069867), (0.231792344, 0.0200179144),
                  (1.01046945, 103.560653)]),
}
# Models whose terms are B / (l^2 - C) rather than B l^2 / (l^2 - C)
_INVERSE_FORM = {"TiO2", "ZnS"}

DEFAULT_MATERIALS = ("MgF2", "SiO2", "Al2O3", "Si3N4", "TiO2")


def refractive_index(material: str, wavelength_nm: np.ndarray) -> np.ndarray:
    lam2 = (np.asarray(wavelength_nm, dtype=float) / 1000.0) ** 2
    A, terms = SELLMEIER[material]
    n2 = np.full_like(lam2, A)
    for B, C in terms:
        n2 += B / (lam2 - C) if material in _INVERSE_FORM else B * lam2 / (lam2 - C)
    return np.sqrt(n2)


# ------------------------------------------------------------------------ TMM
def reflectance(n_layers: np.ndarray, d_nm: np.ndarray, n_sub: np.ndarray,
                wavelength_nm: np.ndarray, angles_deg=(0.0,), n_inc: float = 1.0
                ) -> np.ndarray:
    """Unpolarized reflectance R(lambda, angle) of a lossless multilayer.

    n_layers : (L, W) refractive indices of the layers (incidence side first)
    d_nm     : (L,) physical thicknesses
    n_sub    : (W,) substrate index
    returns  : (A, W) reflectance in [0, 1]
    """
    wl = np.asarray(wavelength_nm, dtype=float)
    th0 = np.deg2rad(np.asarray(angles_deg, dtype=float))[:, None]  # (A, 1)
    s0 = n_inc * np.sin(th0)  # conserved n sin(theta)

    def cos_t(n):  # complex-safe cos(theta) in a medium of index n (W,)
        return np.sqrt(1.0 - (s0 / n) ** 2 + 0j)

    out = []
    for pol in ("s", "p"):
        def eta(n):
            c = cos_t(n)
            return n * c if pol == "s" else n / c

        eta0 = eta(np.full_like(wl, n_inc))
        etas = eta(n_sub)
        # characteristic matrix M = prod_j [[cos d, i sin d / eta], [i eta sin d, cos d]]
        m11 = np.ones_like(eta0)
        m12 = np.zeros_like(eta0)
        m21 = np.zeros_like(eta0)
        m22 = np.ones_like(eta0)
        for n_j, d_j in zip(n_layers, d_nm):
            if d_j == 0.0:
                continue
            delta = 2.0 * np.pi * n_j * d_j * cos_t(n_j) / wl
            e = eta(n_j)
            c, s = np.cos(delta), np.sin(delta)
            a11, a12, a21, a22 = c, 1j * s / e, 1j * e * s, c
            m11, m12, m21, m22 = (m11 * a11 + m12 * a21, m11 * a12 + m12 * a22,
                                  m21 * a11 + m22 * a21, m21 * a12 + m22 * a22)
        B = m11 + m12 * etas
        C = m21 + m22 * etas
        r = (eta0 * B - C) / (eta0 * B + C)
        out.append(np.abs(r) ** 2)
    return 0.5 * (out[0] + out[1])


def reflectance_and_grad(n_layers: np.ndarray, d_nm: np.ndarray, n_sub: np.ndarray,
                         wavelength_nm: np.ndarray, angles_deg=(0.0,), n_inc: float = 1.0):
    """Like :func:`reflectance`, plus dR/dd_j (analytic).

    With M = A_1 ... A_L, dM/dd_j = (A_1..A_{j-1}) dA_j/dd_j (A_{j+1}..A_L) and
    dA_j/dd_j = kappa_j [[-sin, i cos/eta], [i eta cos, -sin]], kappa_j = 2 pi n_j cos_j / lambda.
    From r = (eta0 B - C)/(eta0 B + C):  dr = 2 eta0 (C dB - B dC) / (eta0 B + C)^2,
    and dR = 2 Re(conj(r) dr).  Returns R (A, W) and dR (L, A, W).
    """
    wl = np.asarray(wavelength_nm, dtype=float)
    th0 = np.deg2rad(np.asarray(angles_deg, dtype=float))[:, None]
    s0 = n_inc * np.sin(th0)
    L = len(d_nm)

    def cos_t(n):
        return np.sqrt(1.0 - (s0 / n) ** 2 + 0j)

    def mul(P, Q):
        return (P[0] * Q[0] + P[1] * Q[2], P[0] * Q[1] + P[1] * Q[3],
                P[2] * Q[0] + P[3] * Q[2], P[2] * Q[1] + P[3] * Q[3])

    R_tot, dR_tot = 0.0, 0.0
    for pol in ("s", "p"):
        def eta(n):
            c = cos_t(n)
            return n * c if pol == "s" else n / c

        eta0 = eta(np.full_like(wl, n_inc))
        etas = eta(n_sub)
        one = np.ones_like(eta0)
        zero = np.zeros_like(eta0)
        I = (one, zero, zero, one)
        As, dAs = [], []
        for n_j, d_j in zip(n_layers, d_nm):
            ct = cos_t(n_j)
            kappa = 2.0 * np.pi * n_j * ct / wl
            delta = kappa * d_j
            e = eta(n_j)
            c, s = np.cos(delta), np.sin(delta)
            As.append((c, 1j * s / e, 1j * e * s, c))
            dAs.append((-kappa * s, 1j * kappa * c / e, 1j * kappa * e * c, -kappa * s))
        pre = [I]
        for A in As:
            pre.append(mul(pre[-1], A))
        suf = [I]
        for A in reversed(As):
            suf.append(mul(A, suf[-1]))
        suf = suf[::-1]  # suf[j] = A_j ... A_L (0-based), suf[L] = I
        M = pre[L]
        B = M[0] + M[1] * etas
        C = M[2] + M[3] * etas
        den = eta0 * B + C
        r = (eta0 * B - C) / den
        R_tot = R_tot + 0.5 * np.abs(r) ** 2
        dR = []
        for j in range(L):
            dM = mul(mul(pre[j], dAs[j]), suf[j + 1])
            dB = dM[0] + dM[1] * etas
            dC = dM[2] + dM[3] * etas
            dr = 2.0 * eta0 * (C * dB - B * dC) / den**2
            dR.append(np.real(np.conj(r) * dr))  # 0.5 * 2 Re(...)
        dR_tot = dR_tot + np.array(dR) if L else dR_tot
    return R_tot, dR_tot


def mirror01(z: np.ndarray) -> np.ndarray:
    return 1.0 - np.abs(np.mod(z, 2.0) - 1.0)


# ------------------------------------------------------------------ benchmark
@dataclass
class ARCoating:
    n_layers: int = 5
    materials: tuple = DEFAULT_MATERIALS
    substrate: str = "BK7"
    t_max: float = 300.0          # nm
    wl_min: float = 400.0         # nm
    wl_max: float = 1100.0        # nm
    n_wl: int = 141
    angles_deg: tuple = (0.0,)    # e.g. (0, 20, 40, 60) for omnidirectional
    _wl: np.ndarray = field(init=False, repr=False)
    _n_mat: np.ndarray = field(init=False, repr=False)
    _n_sub: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        self._wl = np.linspace(self.wl_min, self.wl_max, self.n_wl)
        self._n_mat = np.stack([refractive_index(m, self._wl) for m in self.materials])
        self._n_sub = refractive_index(self.substrate, self._wl)

    @property
    def K(self) -> int:
        return len(self.materials)

    def thickness(self, y: np.ndarray) -> np.ndarray:
        return self.t_max * mirror01(np.asarray(y, dtype=float))

    def mean_reflectance(self, c_idx, d_nm) -> float:
        """Objective: mean reflectance in percent over the band (and angles)."""
        n = self._n_mat[np.asarray(c_idx, dtype=int)]
        R = reflectance(n, np.asarray(d_nm, dtype=float), self._n_sub, self._wl,
                        self.angles_deg)
        return float(100.0 * R.mean())

    def mean_reflectance_and_grad(self, c_idx, d_nm):
        """Objective (percent) and its gradient w.r.t. thicknesses (percent / nm)."""
        n = self._n_mat[np.asarray(c_idx, dtype=int)]
        R, dR = reflectance_and_grad(n, np.asarray(d_nm, dtype=float), self._n_sub,
                                     self._wl, self.angles_deg)
        return float(100.0 * R.mean()), 100.0 * dR.reshape(len(dR), -1).mean(axis=1)

    def f(self, c_idx, y) -> float:
        return self.mean_reflectance(c_idx, self.thickness(y))

    def bare_substrate(self) -> float:
        return self.mean_reflectance(np.zeros(0, dtype=int), np.zeros(0))


# Module-level wrappers matching the signatures the existing drivers expect.
_CACHE: dict = {}


def _problem(**kw) -> ARCoating:
    key = tuple(sorted((k, tuple(v) if isinstance(v, (list, tuple)) else v)
                       for k, v in kw.items()))
    if key not in _CACHE:
        _CACHE[key] = ARCoating(**kw)
    return _CACHE[key]


def ar_coating_from_index(x_idx, y, **problem_kw) -> float:
    """BilevelASNG signature: f(category_indices, continuous)."""
    return _problem(**problem_kw).f(x_idx, y)


def ar_coating_thickness(x_idx, d_nm, **problem_kw) -> float:
    """Grey-box signature: thickness in nm directly (box [0, t_max]); pair with
    :func:`ar_coating_thickness_grad` for gradient-based lower levels."""
    return _problem(**problem_kw).mean_reflectance(x_idx, d_nm)


def ar_coating_thickness_grad(x_idx, d_nm, **problem_kw) -> np.ndarray:
    return _problem(**problem_kw).mean_reflectance_and_grad(x_idx, d_nm)[1]


def ar_coating_from_onehot(c, x, K: int, is_proposed: bool = False, **problem_kw) -> float:
    """CatCMA/ICatCMA signature: f(onehot (N,K) or flat (N*K,), continuous)."""
    from .mixed_categorical import proposed_method

    c_flat = np.asarray(c).flatten()
    if is_proposed:
        x = proposed_method(c_flat, x)
    idx = c_flat.reshape(-1, K).argmax(axis=1)
    return _problem(**problem_kw).f(idx, x)
