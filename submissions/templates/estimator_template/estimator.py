"""Minimal HighDimMI estimator submission template."""

from __future__ import annotations

import numpy as np


def estimate_mi(x: np.ndarray, y: np.ndarray, *, seed: int = 0) -> float:
    """Estimate mutual information I(X; Y) in natural-log units (nats).

    Parameters
    ----------
    x : np.ndarray, shape (N, d_x)
        Predictor observations.
    y : np.ndarray, shape (N, d_y)
        Target observations.
    seed : int, keyword-only
        Random seed for any stochastic fitting steps.
    """
    _ = seed
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if x_arr.ndim == 1:
        x_arr = x_arr[:, None]
    if y_arr.ndim == 1:
        y_arr = y_arr[:, None]

    # Standardize columns and drop constant coordinates
    def _prep(a: np.ndarray) -> np.ndarray:
        std = a.std(axis=0, ddof=0)
        keep = std > 0
        if not np.any(keep):
            return np.empty((a.shape[0], 0), dtype=np.float64)
        return (a[:, keep] - a[:, keep].mean(axis=0)) / std[keep]

    xz = _prep(x_arr)
    yz = _prep(y_arr)
    if xz.shape[1] == 0 or yz.shape[1] == 0:
        return 0.0

    n = xz.shape[0]
    ridge = 1e-3
    cxx = (xz.T @ xz) / n + ridge * np.eye(xz.shape[1])
    cyy = (yz.T @ yz) / n + ridge * np.eye(yz.shape[1])
    cxy = (xz.T @ yz) / n

    lx = np.linalg.cholesky(cxx)
    ly = np.linalg.cholesky(cyy)
    whitened = np.linalg.solve(lx, cxy)
    whitened = np.linalg.solve(ly, whitened.T).T
    svals = np.clip(np.linalg.svd(whitened, compute_uv=False), 0.0, 1.0 - 1e-12)
    return float(-0.5 * np.sum(np.log(1.0 - svals * svals)))
