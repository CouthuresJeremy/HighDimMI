"""Monte Carlo MI of a fitted Gaussian mixture."""

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.special import logsumexp
from sklearn.mixture import GaussianMixture

from .._common import _continuous_rows
from ..gaussian import _standardize


def _marginal_log_density(model, values, columns):
    terms = []
    for weight, mean, covariance in zip(
        model.weights_, model.means_, model.covariances_
    ):
        delta = values - mean[columns]
        if model.covariance_type == "diag":
            variance = covariance[columns]
            log_det = np.log(variance).sum()
            radius = np.sum(delta**2 / variance, axis=1)
        else:
            factor = cholesky(covariance[columns, columns], lower=True)
            log_det = 2 * np.log(factor.diagonal()).sum()
            whitened = solve_triangular(factor, delta.T, lower=True)
            radius = np.einsum("ij,ij->j", whitened, whitened)
        terms.append(
            np.log(weight)
            - 0.5 * (values.shape[1] * np.log(2 * np.pi) + log_det + radius)
        )
    return logsumexp(terms, axis=0)


def gaussian_mixture_mi(x, y, *, components=4, draws=2048, max_iter=150, seed=0):
    """Integrate the fitted model's log density ratio with reproducible draws."""
    if not isinstance(components, (int, np.integer)) or components < 1:
        raise ValueError("Use a positive number of Gaussian mixture components.")
    if not isinstance(draws, (int, np.integer)) or draws < 2:
        raise ValueError("Use at least two Monte Carlo draws.")
    if not isinstance(max_iter, (int, np.integer)) or max_iter < 1:
        raise ValueError("Use at least one Gaussian mixture EM iteration.")
    x, y = _continuous_rows(x, y, minimum=max(2, components))
    if not x.shape[1] or not y.shape[1]:
        return 0.0
    rows = np.column_stack((_standardize(x), _standardize(y)))
    model = GaussianMixture(
        n_components=components,
        covariance_type="full" if rows.shape[1] <= 12 else "diag",
        reg_covar=0.005,
        max_iter=max_iter,
        random_state=seed,
    ).fit(rows)
    sample, _ = model.sample(draws)
    split = x.shape[1]
    joint = model.score_samples(sample)
    marginal_x = _marginal_log_density(model, sample[:, :split], slice(None, split))
    marginal_y = _marginal_log_density(model, sample[:, split:], slice(split, None))
    return float(np.mean(joint - marginal_x - marginal_y))
