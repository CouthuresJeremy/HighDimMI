"""Vector–scalar Gaussian copula with a ridge conditional mean."""

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import ndtri
from sklearn.linear_model import Ridge

from .._scalar import _cross_fitted_score


def _ridge_score(x_train, x_test, u_train, u_test):
    y_train, y_test = ndtri(u_train), ndtri(u_test)
    model = Ridge(alpha=0.10 * len(y_train), solver="cholesky").fit(x_train, y_train)
    training_error = y_train - model.predict(x_train)
    variance = max(np.mean(training_error**2), 1e-8)
    test_error = y_test - model.predict(x_test)
    return 0.5 * (y_test**2 - np.log(variance) - test_error**2 / variance)


def ridge_copula_mi(
    x: ArrayLike, y: ArrayLike, *, seed: int = 0, folds: int = 3
) -> float:
    """Return the cross-fitted Gaussian log-score gain for a scalar outcome."""
    return _cross_fitted_score(x, y, _ridge_score, folds=folds, seed=seed)
