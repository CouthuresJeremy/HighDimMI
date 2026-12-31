"""Plug-in mutual information of a regularized multivariate Gaussian."""

import numpy as np
from scipy.linalg import cholesky, solve_triangular

from .._common import _continuous_rows


def _standardize(rows):
    centered = rows.astype(float) - rows.mean(axis=0, dtype=float)
    return centered / centered.std(axis=0)


def _covariance(rows, ridge):
    covariance = rows.T @ rows / len(rows)
    covariance.flat[:: len(covariance) + 1] += ridge * covariance.diagonal()
    return covariance


def _gaussian_information(covariance, split):
    x = cholesky(covariance[:split, :split], lower=True)
    y = cholesky(covariance[split:, split:], lower=True)
    cross = solve_triangular(x, covariance[:split, split:], lower=True)
    whitened = solve_triangular(y, cross.T, lower=True)
    squared = np.linalg.svd(whitened, compute_uv=False) ** 2
    return float(-0.5 * np.log1p(-np.minimum(squared, 1 - np.finfo(float).eps)).sum())


def gaussian_mi(x, y, *, ridge=0.001):
    """Fit a Gaussian to the observed values and evaluate its exact MI."""
    if not np.isfinite(ridge) or ridge <= 0:
        raise ValueError("Gaussian covariance ridge must be positive and finite.")
    x, y = _continuous_rows(x, y)
    if x.shape[1] == 0 or y.shape[1] == 0:
        return 0.0
    rows = np.column_stack((_standardize(x), _standardize(y)))
    return _gaussian_information(_covariance(rows, ridge), x.shape[1])
