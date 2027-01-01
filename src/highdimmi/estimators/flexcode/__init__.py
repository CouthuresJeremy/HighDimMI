"""Vector–scalar MI from cross-fitted FlexCode density estimates."""

import numpy as np
from numpy.typing import ArrayLike
from scipy.integrate import trapezoid
from sklearn.linear_model import Ridge

from .._scalar import (
    _calibrated_log_density,
    _conditional_context,
    _cosine_basis,
    _cross_fitted_score,
)

TERMS = 8
GRID = np.linspace(0, 1, 129)
DENSITY_FLOOR = 0.02


def _density(context, u, model):
    coefficients = model.predict(context)
    raw_density = 1 + np.einsum("ij,ij->i", coefficients, _cosine_basis(u, TERMS))
    grid_density = 1 + coefficients @ _cosine_basis(GRID, TERMS).T
    mass = trapezoid(np.maximum(grid_density, 0), x=GRID, axis=1)
    return DENSITY_FLOOR + (1 - DENSITY_FLOOR) * np.maximum(raw_density, 0) / mass


def _flexcode_score(x_train, x_test, u_train, u_test):
    (training, calibration, heldout), u_fit, u_cal = _conditional_context(
        x_train, x_test, u_train
    )
    model = Ridge(alpha=0.05 * len(u_fit), fit_intercept=False).fit(
        training, _cosine_basis(u_fit, TERMS)
    )
    return _calibrated_log_density(
        _density(calibration, u_cal, model), _density(heldout, u_test, model)
    )


def flexcode_mi(x: ArrayLike, y: ArrayLike, *, seed: int = 0, folds: int = 3) -> float:
    """Return the cross-fitted FlexCode log-score gain for a scalar outcome.

    Repeated outcome values raise ValueError. A constant outcome returns zero.
    """
    return _cross_fitted_score(
        x, y, _flexcode_score, folds=folds, seed=seed, reject_ties=True
    )
