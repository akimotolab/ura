import numpy as np
from scipy.linalg import expm


def generate_matrices(dim_cat: int, dim_con: int, seed: int = 1):
    rng = np.random.default_rng(seed=seed)

    B = 20 * rng.standard_normal((dim_cat + 1, dim_con, dim_con))
    M = B - B.transpose(0, 2, 1)

    eigenvalues_standard = np.logspace(0, 2, base=10, num=dim_con, endpoint=True)
    eigenvalues_illcond = np.logspace(0, 6, base=10, num=dim_con, endpoint=True)

    U_opt_standard = rng.standard_normal((dim_con, dim_cat * dim_cat))
    U_opt_standard /= np.linalg.norm(U_opt_standard)

    V_opt_standard = rng.standard_normal((dim_con, dim_cat))
    V_opt_standard /= np.linalg.norm(V_opt_standard)

    b_opt = rng.standard_normal((dim_con,))
    b_opt /= np.linalg.norm(b_opt)

    return {
        "M": M,
        "eigenvalues_standard": eigenvalues_standard,
        "eigenvalues_illcond": eigenvalues_illcond,
        "U_opt_standard": U_opt_standard,
        "V_opt_standard": V_opt_standard,
        "b_opt": b_opt,
    }


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Sigmoid activation function."""
    return 1 / (1 + np.exp(-z))


def adjust_c_to_x(c: np.ndarray, d_x: int) -> np.ndarray:
    """Adjust c to match dimension d_x for Hadamard product.

    If d_c < d_x, pad c by appending ones.
    If d_c > d_x, truncate c to the first d_x entries.
    """
    d_c = c.shape[0]
    if d_c < d_x:
        return np.concatenate([c, np.ones(d_x - d_c)])
    elif d_c > d_x:
        return c[:d_x]
    return c


def proposed_method(c: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Compute the proposed method transformation: V @ c + b.

    When is_proposed=True, x contains both V (flattened) and b.
    x has shape (n * m + n,) where n is continuous dim and m is categorical dim.
    """
    m = c.shape[0]
    n = x.shape[0] // (m + 1)
    V = x[: n * m].reshape((n, m))
    b = x[n * m :]
    return np.dot(V, c) + b


def ellcig(x: np.ndarray) -> np.ndarray:
    cig = np.ones(x.shape[1]) / np.sqrt(x.shape[1])
    d = np.logspace(0, 3, base=10, num=x.shape[1], endpoint=True)
    y = x * d
    f = 1e4 * np.sum(y**2, axis=1) + (1.0 - 1e4) * np.dot(y, cig) ** 2
    return f


def cat_f(c: np.ndarray) -> float:
    return np.sum(1 - c)


def optimal_x(c: np.ndarray, V_opt: np.ndarray, b_opt: np.ndarray) -> np.ndarray:
    return np.dot(V_opt, c) + b_opt


def optimal_x_tanh(c: np.ndarray, V_opt: np.ndarray, b_opt: np.ndarray) -> np.ndarray:
    return np.tanh(np.dot(V_opt, c) + b_opt)


def optimal_x_quadratic(c: np.ndarray, U_opt: np.ndarray, b_opt: np.ndarray) -> np.ndarray:
    return np.dot(U_opt, np.kron(c, c)) + b_opt


def optimal_x_expaffine(c: np.ndarray, V_opt: np.ndarray, b_opt: np.ndarray) -> np.ndarray:
    return np.exp(np.dot(V_opt, c) + b_opt)


def get_rot_ell_matrix(M: np.ndarray, c: np.ndarray, eigenvalues: np.ndarray) -> np.ndarray:
    S = M[0] + (c @ M[1:].reshape(c.shape[0], -1)).reshape(M[0].shape)
    U = expm(S)
    return np.dot(U * eigenvalues, U.T)


def interaction_type_I(
    c: np.ndarray,
    x: np.ndarray,
    b_opt: np.ndarray,
    M: np.ndarray,
    eigenvalues: np.ndarray,
    is_proposed: bool = False,
    use_mahalanobis: bool = False,
) -> float:
    if is_proposed:
        x = proposed_method(c, x)
    c_adj = adjust_c_to_x(c, x.shape[0])
    vec = x * c_adj - b_opt
    if use_mahalanobis:
        A = get_rot_ell_matrix(M, c, eigenvalues)
        sq_norm = np.dot(vec, np.dot(A, vec))
    else:
        sq_norm = np.linalg.norm(vec) ** 2
    return sq_norm


def interaction_type_II(
    c: np.ndarray,
    x: np.ndarray,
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
    if is_proposed:
        x = proposed_method(c, x)

    V_opt = V_opt_standard * alpha
    U_opt = U_opt_standard * alpha

    if optimal_x_mapping == "affine":
        x_opt = optimal_x(c, V_opt, b_opt)
    elif optimal_x_mapping == "tanh":
        x_opt = optimal_x_tanh(c, V_opt, b_opt)
    elif optimal_x_mapping == "quad":
        x_opt = optimal_x_quadratic(c, U_opt, b_opt)
    elif optimal_x_mapping == "exp":
        x_opt = optimal_x_expaffine(c, V_opt, b_opt)
    else:
        raise ValueError(f"Unknown optimal_x_mapping: '{optimal_x_mapping}'")
    vec = x - x_opt
    if use_mahalanobis:
        A = get_rot_ell_matrix(M, c, eigenvalues)
        sq_norm = np.dot(vec, np.dot(A, vec))
    else:
        sq_norm = np.linalg.norm(vec) ** 2
    return cat_f(c) + sq_norm


def interaction_type_III(
    c: np.ndarray,
    x: np.ndarray,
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
    if is_proposed:
        x = proposed_method(c, x)

    V_opt = V_opt_standard * alpha
    U_opt = U_opt_standard * alpha

    if optimal_x_mapping == "affine":
        x_opt = optimal_x(c, V_opt, b_opt)
    elif optimal_x_mapping == "tanh":
        x_opt = optimal_x_tanh(c, V_opt, b_opt)
    elif optimal_x_mapping == "quad":
        x_opt = optimal_x_quadratic(c, U_opt, b_opt)
    elif optimal_x_mapping == "exp":
        x_opt = optimal_x_expaffine(c, V_opt, b_opt)
    else:
        raise ValueError(f"Unknown optimal_x_mapping: '{optimal_x_mapping}'")
    c_adj = adjust_c_to_x(c, x.shape[0])
    vec = x * c_adj - x_opt
    if use_mahalanobis:
        A = get_rot_ell_matrix(M, c, eigenvalues)
        sq_norm = np.dot(vec, np.dot(A, vec))
    else:
        sq_norm = np.linalg.norm(vec) ** 2
    return sq_norm
