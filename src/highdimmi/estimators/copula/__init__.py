"""Gaussian-copula MI with a shrinkage covariance estimate."""

import numpy as np
from numpy.typing import ArrayLike
from scipy.linalg import cholesky
from sklearn.covariance import ledoit_wolf

from .._common import _normal_scores


def _logdet(covariance):
    factor = cholesky(covariance, lower=True, check_finite=False)
    return 2 * np.log(factor.diagonal()).sum()


def gaussian_copula_mi(x: ArrayLike, y: ArrayLike) -> float:
    """Estimate Gaussian-copula MI with regularized covariance, in nats.

    Columns are converted to normal scores using midranks. Constant columns
    are removed. A Gaussian copula models the dependence among the scores.
    """
    x_scores, y_scores = _normal_scores(x, y)
    split = x_scores.shape[1]
    if split == 0 or y_scores.shape[1] == 0:
        return 0.0

    joint = np.column_stack((x_scores, y_scores))
    covariance, shrinkage = ledoit_wolf(joint)
    if shrinkage < 1e-8:
        # A small additional ridge covers degenerate samples with zero shrinkage.
        covariance.flat[:: len(covariance) + 1] += 1e-8 * covariance.diagonal().mean()

    log_ratio = (
        _logdet(covariance[:split, :split])
        + _logdet(covariance[split:, split:])
        - _logdet(covariance)
    )
    return max(0.0, float(log_ratio / 2))
