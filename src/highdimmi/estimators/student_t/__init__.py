"""Elliptical Student-t mutual information with a radial tail fit."""

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import minimize_scalar
from scipy.special import digamma, gammaln
from scipy.stats import f

from .._common import _continuous_rows
from ..gaussian import _covariance, _gaussian_information, _standardize


def _radial_df(radius, dimension):
    probabilities = (0.25, 0.5, 0.75, 0.9)
    observed = np.log(
        np.maximum(np.quantile(radius, probabilities), np.finfo(float).tiny)
    )
    observed -= observed[1]

    def loss(log_df):
        candidate = np.log(f.ppf(probabilities, dimension, np.exp(log_df)))
        return np.sum((observed - (candidate - candidate[1])) ** 2)

    df = np.exp(
        minimize_scalar(loss, bounds=(np.log(1.0), np.log(2000.0)), method="bounded").x
    )
    return np.inf if df > 1900 else float(df)


def _tail_information(df, dx, dy):
    if np.isinf(df):
        return 0.0

    def term(value):
        half = value / 2
        return gammaln(half) - half * digamma(half)

    return max(0.0, term(df) + term(df + dx + dy) - term(df + dx) - term(df + dy))


def student_t_mi(x, y, *, df=None, ridge=0.001):
    """Fit a common-tail elliptical model and evaluate its exact Student-t MI."""
    if not np.isfinite(ridge) or ridge <= 0:
        raise ValueError("Student-t scatter ridge must be positive and finite.")
    if df is not None and (np.isnan(df) or df <= 0):
        raise ValueError("Student-t degrees of freedom must be positive.")
    x, y = _continuous_rows(x, y, minimum=4)
    dx, dy = x.shape[1], y.shape[1]
    if not dx or not dy:
        return 0.0
    rows = np.column_stack((_standardize(x), _standardize(y)))
    scatter = _covariance(rows, ridge)
    if df is None or np.isfinite(df):
        whitened = solve_triangular(cholesky(scatter, lower=True), rows.T, lower=True)
        radius = np.einsum("ij,ij->j", whitened, whitened)
        if df is None:
            df = _radial_df(radius, dx + dy)
        if np.isfinite(df):
            weights = (df + dx + dy) / (df + radius)
            center = np.average(rows, weights=weights, axis=0)
            scatter = _covariance((rows - center) * np.sqrt(weights[:, None]), ridge)
    return _gaussian_information(scatter, dx) + _tail_information(df, dx, dy)
