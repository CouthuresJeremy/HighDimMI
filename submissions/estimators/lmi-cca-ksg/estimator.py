"""Latent Mutual Information via Cross-Fitted Ridge CCA + KSG-1 (LMI / BMI baseline).

Follows the two-stage latent MI paradigm (Gowri et al., 2024; Czyz et al., 2023):
1. Within each fold, map columns to normal scores using training-fold ranks and
   linear CDF interpolation on held-out rows (avoiding the rank-lattice leak).
2. Learn low-dimensional latent projections (T_X(X), T_Y(Y)) via ridge-regularized
   CCA, choosing the ridge penalty and latent rank on an inner validation split.
3. Estimate I(T_X(X); T_Y(Y)) on held-out rows with KSG-1 (Chebyshev k-NN).

Supports both Vector-Scalar and Vector-Vector inputs.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import eigh
from scipy.spatial import cKDTree
from scipy.special import digamma, ndtri


def _as_2d_float(arr: np.ndarray, name: str) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 1:
        a = a[:, None]
    if a.ndim != 2 or a.shape[1] == 0:
        raise ValueError(f"{name} must be a 1-D or 2-D array with at least one feature.")
    if not np.isfinite(a).all():
        raise ValueError(f"{name} must contain only finite real values.")
    return a


def _spread_ties_columns(a: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Spread tied values uniformly inside their rank intervals (preserves MI)."""
    out = np.empty_like(a, dtype=np.float64)
    n = len(a)
    for j in range(a.shape[1]):
        col = a[:, j]
        uniq, inv = np.unique(col, return_inverse=True)
        if len(uniq) == n:
            out[:, j] = col
        else:
            out[:, j] = inv.astype(np.float64) + rng.random(n)
    return out


def _column_normal_scores(a: np.ndarray) -> np.ndarray:
    """Columnwise normal scores of X computed once (marginal-only, no Y leakage)."""
    n, d = a.shape
    out = np.empty((n, d), dtype=np.float64)
    z_grid = ndtri((np.arange(n, dtype=np.float64) + 0.5) / n)
    for j in range(d):
        col = a[:, j]
        order = np.argsort(col, kind="stable")
        s = col[order]
        is_new = np.empty(n, dtype=bool)
        is_new[0] = True
        is_new[1:] = s[1:] != s[:-1]
        if is_new.all():
            out[order, j] = z_grid
        else:
            starts = np.flatnonzero(is_new)
            ends = np.r_[starts[1:], n]
            mid_u = (0.5 * (starts + ends - 1) + 0.5) / n
            out[order, j] = np.repeat(ndtri(mid_u), ends - starts)
    return out


def _fit_apply_rank_normal(
    train: np.ndarray, test: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Map training columns to normal scores and held-out columns via linear CDF interpolation."""
    n_tr, d = train.shape
    n_te = len(test)
    z_tr = np.empty((n_tr, d), dtype=np.float64)
    z_te = np.empty((n_te, d), dtype=np.float64)
    u_grid = (np.arange(n_tr, dtype=np.float64) + 0.5) / n_tr
    z_grid = ndtri(u_grid)
    u_lo = 0.5 / (n_tr + 1.0)
    u_hi = 1.0 - u_lo

    for j in range(d):
        col_tr = train[:, j]
        order = np.argsort(col_tr, kind="stable")
        s_tr = col_tr[order]
        # Average rank for any ties in X
        is_new = np.empty(n_tr, dtype=bool)
        is_new[0] = True
        is_new[1:] = s_tr[1:] != s_tr[:-1]
        if is_new.all():
            z_tr[order, j] = z_grid
            u_te = np.interp(test[:, j], s_tr, u_grid)
        else:
            starts = np.flatnonzero(is_new)
            ends = np.r_[starts[1:], n_tr]
            mid_u = (0.5 * (starts + ends - 1) + 0.5) / n_tr
            z_tr[order, j] = np.repeat(ndtri(mid_u), ends - starts)
            u_te = np.interp(test[:, j], s_tr[starts], mid_u)
        z_te[:, j] = ndtri(np.clip(u_te, u_lo, u_hi))
    return z_tr, z_te


def _rank_normal_inplace(a: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Columnwise normal scores for KSG preprocessing on a single held-out block."""
    a = _spread_ties_columns(a, rng)
    n, d = a.shape
    out = np.empty((n, d), dtype=np.float64)
    z_grid = ndtri((np.arange(n, dtype=np.float64) + 0.5) / n)
    for j in range(d):
        order = np.argsort(a[:, j], kind="stable")
        out[order, j] = z_grid
    return out


def _ksg1_mi(x: np.ndarray, y: np.ndarray, *, k: int = 5, rng: np.random.Generator) -> float:
    """KSG-1 estimator (Chebyshev norm) on normal-scored low-dimensional projections."""
    n = len(x)
    if n <= k + 2 or x.shape[1] == 0 or y.shape[1] == 0:
        return 0.0
    xs = _rank_normal_inplace(x, rng)
    ys = _rank_normal_inplace(y, rng)
    joint = np.column_stack((xs, ys))
    distances, _ = cKDTree(joint).query(joint, k=[k + 1], p=np.inf, workers=1)
    radii = np.nextafter(distances[:, 0], 0.0)
    x_counts = cKDTree(xs).query_ball_point(xs, radii, p=np.inf, return_length=True, workers=1)
    y_counts = cKDTree(ys).query_ball_point(ys, radii, p=np.inf, return_length=True, workers=1)
    return float(digamma(k) + digamma(n) - np.mean(digamma(x_counts) + digamma(y_counts)))


def _cca_eigs(zx: np.ndarray, zy: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Precompute Gram eigendecompositions and projected cross-covariance once."""
    n = np.float32(len(zx))
    zx32 = zx.astype(np.float32, copy=False)
    zy32 = zy.astype(np.float32, copy=False)
    gx = (zx32.T @ zx32) / n
    gy = (zy32.T @ zy32) / n
    ex, qx = eigh(gx)
    ey, qy = eigh(gy)
    ex = np.maximum(ex.astype(np.float64), 0.0)
    ey = np.maximum(ey.astype(np.float64), 0.0)
    qx64 = qx.astype(np.float64)
    qy64 = qy.astype(np.float64)
    cq = qx64.T @ ((zx32.T @ zy32).astype(np.float64) / float(n)) @ qy64
    return ex, qx64, ey, qy64, cq


def _cca_directions(
    ex: np.ndarray,
    qx: np.ndarray,
    ey: np.ndarray,
    qy: np.ndarray,
    cq: np.ndarray,
    lam: float,
    max_r: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve ridge CCA at penalty `lam` from precomputed eigendecompositions."""
    inv_x = 1.0 / np.sqrt(ex + lam)
    inv_y = 1.0 / np.sqrt(ey + lam)
    whitened = (inv_x[:, None] * cq) * inv_y[None, :]
    u, _, vt = np.linalg.svd(whitened, full_matrices=False)
    r = min(max_r, u.shape[1], vt.shape[0])
    wx = (qx * inv_x[None, :]) @ u[:, :r]
    wy = (qy * inv_y[None, :]) @ vt[:r].T
    return wx, wy


def estimate_mi(x: np.ndarray, y: np.ndarray, *, seed: int = 0) -> float:
    """Estimate I(X; Y) in nats using cross-fitted ridge CCA + KSG-1."""
    x = _as_2d_float(x, "X")
    y = _as_2d_float(y, "Y")
    if len(x) != len(y):
        raise ValueError(f"X and Y must have the same number of rows ({len(x)} vs {len(y)}).")
    n = len(x)
    if n < 64:
        return 0.0

    x_keep = x.max(axis=0) != x.min(axis=0)
    y_keep = y.max(axis=0) != y.min(axis=0)
    if not x_keep.any() or not y_keep.any():
        return 0.0
    x = x[:, x_keep]
    y = y[:, y_keep]

    rng = np.random.default_rng(seed)
    zx_all = _column_normal_scores(x)
    y_cont = _spread_ties_columns(y, np.random.default_rng([seed, 104729]))

    folds = 4
    part = rng.permutation(n) % folds
    max_dim = min(x.shape[1], y_cont.shape[1], 8)
    candidate_ranks = sorted({r for r in (1, 2, 4, max_dim) if 1 <= r <= max_dim})
    lam_grid = (1e-3, 1e-1, 1.0, 10.0)
    k_nn = 5

    fold_estimates = []
    for f in range(folds):
        tr_idx = np.flatnonzero(part != f)
        te_idx = np.flatnonzero(part == f)
        zx_tr, zx_te = zx_all[tr_idx], zx_all[te_idx]
        zy_tr, zy_te = _fit_apply_rank_normal(y_cont[tr_idx], y_cont[te_idx])

        # Inner 80/20 split of training fold to select (lam, rank) without touching held-out fold
        n_tr = len(tr_idx)
        inner_perm = np.random.default_rng([seed, f, 31]).permutation(n_tr)
        n_val = max(k_nn + 16, n_tr // 5)
        val_i = inner_perm[:n_val]
        fit_i = inner_perm[n_val:]

        ex_f, qx_f, ey_f, qy_f, cq_f = _cca_eigs(zx_tr[fit_i], zy_tr[fit_i])
        best_score = -np.inf
        best_cfg = (1.0, 1)
        eval_rng = np.random.default_rng([seed, f, 97])

        for lam in lam_grid:
            wx_full, wy_full = _cca_directions(ex_f, qx_f, ey_f, qy_f, cq_f, lam, max_dim)
            tx_val = zx_tr[val_i] @ wx_full
            ty_val = zy_tr[val_i] @ wy_full
            for r in candidate_ranks:
                score = _ksg1_mi(tx_val[:, :r], ty_val[:, :r], k=k_nn, rng=eval_rng)
                if score > best_score:
                    best_score = score
                    best_cfg = (lam, r)

        # Refit chosen (lam, r) on full training fold and evaluate KSG-1 on held-out fold
        best_lam, best_r = best_cfg
        ex_t, qx_t, ey_t, qy_t, cq_t = _cca_eigs(zx_tr, zy_tr)
        wx, wy = _cca_directions(ex_t, qx_t, ey_t, qy_t, cq_t, best_lam, best_r)
        tx_te = zx_te @ wx
        ty_te = zy_te @ wy
        est = _ksg1_mi(tx_te, ty_te, k=k_nn, rng=np.random.default_rng([seed, f, 199]))
        fold_estimates.append(est)

    return float(np.mean(fold_estimates))
