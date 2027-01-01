"""Vector–scalar MI using an increasing conditional cubic spline flow."""

import numpy as np
from numpy.typing import ArrayLike
from scipy.interpolate import BSpline
from scipy.optimize import minimize
from scipy.special import softmax

from .._scalar import _calibrated_log_density, _conditional_context, _cross_fitted_score

DEGREE = 2
KNOTS = np.r_[0, 0, np.linspace(0, 1, 11), 1, 1]
BASIS_MASS = (KNOTS[DEGREE + 1 :] - KNOTS[: -DEGREE - 1]) / (DEGREE + 1)
LOG_BASE_WEIGHTS = np.log(BASIS_MASS)
DENSITY_FLOOR = 0.01
PENALTY = 0.025


def _spline_basis(u):
    return BSpline.design_matrix(u, KNOTS, DEGREE).toarray() / BASIS_MASS


def _density(context, basis, weights):
    mixture_weights = softmax(context @ weights + LOG_BASE_WEIGHTS, axis=1)
    mixture = np.einsum("ij,ij->i", mixture_weights, basis)
    return DENSITY_FLOOR + (1 - DENSITY_FLOOR) * mixture, mixture_weights, mixture


def _fit(context, basis):
    shape = (context.shape[1], basis.shape[1])

    def objective(flat_weights):
        weights = flat_weights.reshape(shape)
        density, mixture_weights, mixture = _density(context, basis, weights)
        loss = -np.log(density).mean() + 0.5 * PENALTY * np.sum(weights[1:] ** 2)
        derivative = (
            -((1 - DENSITY_FLOOR) / len(context))
            * mixture_weights
            * ((basis - mixture[:, None]) / density[:, None])
        )
        gradient = context.T @ derivative
        gradient[1:] += PENALTY * weights[1:]
        return loss, gradient.ravel()

    fitted = minimize(
        objective,
        np.zeros(np.prod(shape)),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 200},
    )
    if not fitted.success:
        raise RuntimeError(f"Conditional spline fit failed: {fitted.message}")
    return fitted.x.reshape(shape)


def _spline_score(x_train, x_test, u_train, u_test):
    (training, calibration, heldout), u_fit, u_cal = _conditional_context(
        x_train, x_test, u_train
    )
    weights = _fit(training, _spline_basis(u_fit))
    calibration_density, _, _ = _density(calibration, _spline_basis(u_cal), weights)
    heldout_density, _, _ = _density(heldout, _spline_basis(u_test), weights)
    return _calibrated_log_density(calibration_density, heldout_density)


def spline_flow_mi(
    x: ArrayLike, y: ArrayLike, *, seed: int = 0, folds: int = 3
) -> float:
    """Return the cross-fitted spline-flow log-score gain for a scalar outcome.

    Repeated outcome values raise ValueError. A constant outcome returns zero.
    """
    return _cross_fitted_score(
        x, y, _spline_score, folds=folds, seed=seed, reject_ties=True
    )
