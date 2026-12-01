"""Multi-category interaction functions for benchmark experiments.

Each categorical variable has K >= 2 possible values (binary is the K=2 special case).
The categorical vector c is passed as a one-hot matrix (n_ca, K) or its flattened form
(n_ca * K,). The optimal category for every variable is index 0.
"""

import numpy as np

from .mixed_categorical import (
    get_rot_ell_matrix,
    optimal_x,
    optimal_x_expaffine,
    optimal_x_quadratic,
    optimal_x_tanh,
    proposed_method,
)


def generate_matrices_multicat(dim_cat: int, K: int, dim_con: int, seed: int = 1) -> dict:
    """Generate random matrices for multi-category interaction functions.

    dim_cat: number of categorical variables
    K: number of categories per variable
    dim_con: continuous dimension

    The encoded dimension is enc = dim_cat * K (flattened one-hot per variable).
    V_opt_standard has shape (dim_con, enc).
    M has shape (enc + 1, dim_con, dim_con) for the Mahalanobis variant.
    """
    rng = np.random.default_rng(seed=seed)
    enc = dim_cat * K

    B = 20 * rng.standard_normal((enc + 1, dim_con, dim_con))
    M = B - B.transpose(0, 2, 1)

    eigenvalues_standard = np.logspace(0, 2, base=10, num=dim_con, endpoint=True)
    eigenvalues_illcond = np.logspace(0, 6, base=10, num=dim_con, endpoint=True)

    V_opt_standard = rng.standard_normal((dim_con, enc))
    V_opt_standard /= np.linalg.norm(V_opt_standard)

    U_opt_standard = rng.standard_normal((dim_con, enc * enc))
    U_opt_standard /= np.linalg.norm(U_opt_standard)

    b_opt = rng.standard_normal((dim_con,))
    b_opt /= np.linalg.norm(b_opt)

    return {
        "M": M,
        "eigenvalues_standard": eigenvalues_standard,
        "eigenvalues_illcond": eigenvalues_illcond,
        "V_opt_standard": V_opt_standard,
        "U_opt_standard": U_opt_standard,
        "b_opt": b_opt,
    }


def cat_f_multicat(c: np.ndarray, K: int) -> float:
    """Categorical cost: number of variables NOT at category 0.

    c: one-hot matrix (n_ca, K) or flattened one-hot (n_ca * K,).
    Minimum value is 0 when all variables select category 0.
    """
    if c.ndim == 2:
        return float(c.shape[0] - c[:, 0].sum())
    n_ca = c.shape[0] // K
    return float(n_ca - c[::K].sum())


def interaction_type_II_multicat_from_index(
    x_idx: np.ndarray,
    y: np.ndarray,
    K: int,
    V_opt_standard: np.ndarray,
    U_opt_standard: np.ndarray,
    b_opt: np.ndarray,
    M: np.ndarray,
    eigenvalues: np.ndarray,
    alpha: float = 1.0,
    optimal_x_mapping: str = "affine",
    use_mahalanobis: bool = False,
) -> float:
    """Wrapper for BilevelASNG: converts integer category-index vector to one-hot flat.

    x_idx: integer array of shape (n_ca,) with values in {0, ..., K-1}.
    Category 0 is optimal for every variable (cat_f = count of vars with index != 0).
    """
    c_flat = np.eye(K, dtype=float)[x_idx].flatten()
    return interaction_type_II_multicat(
        c_flat,
        y,
        K=K,
        V_opt_standard=V_opt_standard,
        U_opt_standard=U_opt_standard,
        b_opt=b_opt,
        M=M,
        eigenvalues=eigenvalues,
        alpha=alpha,
        optimal_x_mapping=optimal_x_mapping,
        use_mahalanobis=use_mahalanobis,
    )


def interaction_type_II_multicat(
    c: np.ndarray,
    x: np.ndarray,
    K: int,
    V_opt_standard: np.ndarray,
    U_opt_standard: np.ndarray,
    b_opt: np.ndarray,
    M: np.ndarray,
    eigenvalues: np.ndarray,
    alpha: float = 1.0,
    is_proposed: bool = False,
    optimal_x_mapping: str = "affine",
    use_mahalanobis: bool = False,
) -> float:
    """Type-II interaction with K >= 2 categories per variable.

    f(c, x) = cat_f(c) + ||x - x_opt(c)||^2

    c: one-hot matrix (n_ca, K) or flattened one-hot (n_ca * K,).
    x_opt(c) depends on which category is selected for each variable via V_opt @ c_flat.
    Minimum is 0 when all variables choose category 0 and x = x_opt(c).

    When is_proposed=True (ICatCMA), x encodes a matrix V_param (n_co x n_ca*K) and bias
    b_param (n_co) of total length n_co*(n_ca*K+1). The actual continuous point used in the
    objective is V_param @ c_flat + b_param, learned jointly with the categorical variables.
    """
    c_flat = c.flatten() if c.ndim == 2 else c
    if is_proposed:
        x = proposed_method(c_flat, x)

    V_opt = V_opt_standard * alpha
    U_opt = U_opt_standard * alpha

    if optimal_x_mapping == "affine":
        x_opt = optimal_x(c_flat, V_opt, b_opt)
    elif optimal_x_mapping == "tanh":
        x_opt = optimal_x_tanh(c_flat, V_opt, b_opt)
    elif optimal_x_mapping == "quad":
        x_opt = optimal_x_quadratic(c_flat, U_opt, b_opt)
    elif optimal_x_mapping == "exp":
        x_opt = optimal_x_expaffine(c_flat, V_opt, b_opt)
    else:
        raise ValueError(f"Unknown optimal_x_mapping: '{optimal_x_mapping}'")

    vec = x - x_opt
    if use_mahalanobis:
        A = get_rot_ell_matrix(M, c_flat, eigenvalues)
        sq_norm = np.dot(vec, np.dot(A, vec))
    else:
        sq_norm = np.linalg.norm(vec) ** 2
    return cat_f_multicat(c, K) + sq_norm


def interaction_type_II_multicat_grad_from_index(
    x_idx: np.ndarray,
    y: np.ndarray,
    K: int,
    V_opt_standard: np.ndarray,
    U_opt_standard: np.ndarray,
    b_opt: np.ndarray,
    M: np.ndarray,
    eigenvalues: np.ndarray,
    alpha: float = 1.0,
    optimal_x_mapping: str = "affine",
    use_mahalanobis: bool = False,
) -> np.ndarray:
    """Gradient w.r.t. the continuous variables of interaction_type_II_multicat_from_index:
    d/dy [cat_f(c) + (y - y_opt)^T A (y - y_opt)] = 2 A (y - y_opt)  (A symmetric; A = I if
    not use_mahalanobis)."""
    c_flat = np.eye(K, dtype=float)[x_idx].flatten()
    V_opt, U_opt = V_opt_standard * alpha, U_opt_standard * alpha
    y_opt = {
        "affine": lambda: optimal_x(c_flat, V_opt, b_opt),
        "tanh": lambda: optimal_x_tanh(c_flat, V_opt, b_opt),
        "quad": lambda: optimal_x_quadratic(c_flat, U_opt, b_opt),
        "exp": lambda: optimal_x_expaffine(c_flat, V_opt, b_opt),
    }[optimal_x_mapping]()
    vec = np.asarray(y, dtype=float) - y_opt
    if use_mahalanobis:
        return 2.0 * get_rot_ell_matrix(M, c_flat, eigenvalues) @ vec
    return 2.0 * vec
