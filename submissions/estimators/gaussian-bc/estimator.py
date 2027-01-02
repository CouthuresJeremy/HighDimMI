"""Bias-corrected multivariate Gaussian mutual information (Bartlett-Wishart / Cai et al. 2015).

Computes exact sample Gaussian MI from canonical correlations and subtracts the
closed-form finite-sample Wishart digamma bias:

    Delta(n, r_x, r_y) = 0.5 * sum_{j=1}^{r_y} [psi((n - j) / 2) - psi((n - r_x - j) / 2)]

where r_x and r_y are the numerical ranks of the centered blocks. When
r_x + r_y >= n - 2 (the high-dimensional p >= n regime where the sample
covariance is singular), falls back to 4-fold cross-fitted ridge-CCA Gaussian MI.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import eigh
from scipy.special import digamma


def _as_2d_float(arr: np.ndarray, name: str) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 1:
        a = a[:, None]
    if a.ndim != 2 or a.shape[1] == 0:
        raise ValueError(f"{name} must be a 1-D or 2-D array with at least one feature.")
    if not np.isfinite(a).all():
        raise ValueError(f"{name} must contain only finite real values.")
    return a


def _orthonormal_basis(block: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    """Return an orthonormal column basis for the centered block via Gram eigh."""
    centered = block - block.mean(axis=0, keepdims=True)
    stds = centered.std(axis=0, keepdims=True)
    keep = stds[0] > 0.0
    if not keep.any():
        return np.empty((len(block), 0), dtype=np.float64)
    z = centered[:, keep] / stds[:, keep]
    n, d = z.shape
    if d <= n:
        gram = z.T @ z
        evals, evecs = eigh(gram)
        mask = evals > tol * max(float(evals[-1]), 1.0)
        if not mask.any():
            return np.empty((n, 0), dtype=np.float64)
        return (z @ evecs[:, mask]) / np.sqrt(evals[mask])[None, :]
    gram = z @ z.T
    evals, evecs = eigh(gram)
    mask = evals > tol * max(float(evals[-1]), 1.0)
    return evecs[:, mask]


def _wishart_mi_bias(n: int, r_x: int, r_y: int) -> float:
    """Exact finite-sample expectation bias E[I_MLE] - I_true under joint normality."""
    j = np.arange(1, r_y + 1, dtype=np.float64)
    return float(0.5 * np.sum(digamma(0.5 * (n - j)) - digamma(0.5 * (n - r_x - j))))


def _cross_fitted_ridge_gaussian(
    x: np.ndarray, y: np.ndarray, *, seed: int = 0, folds: int = 4
) -> float:
    """Fallback for r_x + r_y >= n - 2: cross-fitted ridge-CCA Gaussian MI."""
    n = len(x)
    if n < 2 * folds:
        return 0.0
    rng = np.random.default_rng(seed)
    part = rng.permutation(n) % folds
    r_max = min(x.shape[1], y.shape[1], 16)
    fold_vals = []
    for f in range(folds):
        tr = part != f
        te = part == f
        xtr, xte = x[tr], x[te]
        ytr, yte = y[tr], y[te]
        xm, xs = xtr.mean(0), np.maximum(xtr.std(0), 1e-12)
        ym, ys = ytr.mean(0), np.maximum(ytr.std(0), 1e-12)
        zx_tr, zx_te = (xtr - xm) / xs, (xte - xm) / xs
        zy_tr, zy_te = (ytr - ym) / ys, (yte - ym) / ys
        ntr = len(zx_tr)
        gx = (zx_tr.T @ zx_tr) / ntr + 0.1 * np.eye(zx_tr.shape[1])
        gy = (zy_tr.T @ zy_tr) / ntr + 0.1 * np.eye(zy_tr.shape[1])
        ex, qx = eigh(gx)
        ey, qy = eigh(gy)
        c = (zx_tr.T @ zy_tr) / ntr
        whitened = ((qx.T @ c @ qy) / np.sqrt(np.maximum(ex, 1e-12))[:, None]) / np.sqrt(
            np.maximum(ey, 1e-12)
        )[None, :]
        u, _, vt = np.linalg.svd(whitened, full_matrices=False)
        wx = (qx / np.sqrt(np.maximum(ex, 1e-12))[None, :]) @ u[:, :r_max]
        wy = (qy / np.sqrt(np.maximum(ey, 1e-12))[None, :]) @ vt[:r_max].T
        tx_te = zx_te @ wx
        ty_te = zy_te @ wy
        # Bias-corrected low-dim Gaussian MI on the held-out projected coordinates
        ux = _orthonormal_basis(tx_te)
        uy = _orthonormal_basis(ty_te)
        if ux.shape[1] == 0 or uy.shape[1] == 0 or ux.shape[1] + uy.shape[1] >= len(tx_te) - 2:
            fold_vals.append(0.0)
            continue
        sv = np.linalg.svd(ux.T @ uy, compute_uv=False)
        sq = np.minimum(sv * sv, 1.0 - np.finfo(np.float64).eps)
        mi_raw = float(-0.5 * np.log1p(-sq).sum())
        fold_vals.append(mi_raw - _wishart_mi_bias(len(tx_te), ux.shape[1], uy.shape[1]))
    return float(np.mean(fold_vals))


def estimate_mi(x: np.ndarray, y: np.ndarray, *, seed: int = 0) -> float:
    """Estimate I(X; Y) in nats via Wishart bias-corrected Gaussian MI."""
    x = _as_2d_float(x, "X")
    y = _as_2d_float(y, "Y")
    if len(x) != len(y):
        raise ValueError(f"X and Y must have the same number of rows ({len(x)} vs {len(y)}).")
    n = len(x)
    if n < 8:
        return 0.0

    # Keep only non-constant columns
    x_keep = x.std(axis=0) > 0.0
    y_keep = y.std(axis=0) > 0.0
    if not x_keep.any() or not y_keep.any():
        return 0.0
    x = x[:, x_keep]
    y = y[:, y_keep]

    if x.shape[1] + y.shape[1] >= n - 2:
        return _cross_fitted_ridge_gaussian(x, y, seed=seed)

    ux = _orthonormal_basis(x)
    uy = _orthonormal_basis(y)
    r_x, r_y = ux.shape[1], uy.shape[1]
    if r_x == 0 or r_y == 0:
        return 0.0
    if r_x + r_y >= n - 2:
        return _cross_fitted_ridge_gaussian(x, y, seed=seed)

    sv = np.linalg.svd(ux.T @ uy, compute_uv=False)
    sq = np.minimum(sv * sv, 1.0 - np.finfo(np.float64).eps)
    mi_mle = float(-0.5 * np.log1p(-sq).sum())
    bias = _wishart_mi_bias(n, r_x, r_y)
    return float(mi_mle - bias)
