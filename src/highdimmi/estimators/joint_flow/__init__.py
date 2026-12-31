"""Triangular conditional-affine joint flow with Monte Carlo marginal MI."""

import numpy as np
from scipy.linalg import cholesky
from scipy.special import logsumexp
from sklearn.linear_model import Ridge

from .._common import _continuous_rows
from .._conditional_features import _expanded_block, _select_nonlinear
from ..gaussian import _covariance, _standardize
from ..gaussian_flow import _block_flow


def _scale_features(rows, means, indices):
    local = np.clip(rows[:, indices], -6, 6)
    return np.column_stack((local, local**2, means))


def _conditional_log_density(y, mean, scale):
    return np.sum(-0.5 * ((y - mean) / scale) ** 2 - np.log(scale), axis=-1)


def joint_flow_mi(x, y, *, draws=1024, seed=0):
    """Fit a joint triangular flow and integrate its scalar or vector marginal numerically."""
    if not isinstance(draws, (int, np.integer)) or draws < 8:
        raise ValueError("Use at least eight draws for joint-flow integration.")
    x, y = _continuous_rows(x, y, minimum=8)
    if not x.shape[1] or not y.shape[1]:
        return 0.0
    zx, zy = _standardize(_block_flow(x)), _standardize(_block_flow(y))
    indices = _select_nonlinear(zx, zy)
    features = _expanded_block(zx, indices)
    mean_fit = Ridge(alpha=0.08 * len(zx), solver="cholesky").fit(features, zy)
    mean = np.reshape(mean_fit.predict(features), (-1, zy.shape[1]))
    residual = zy - mean
    scale_train = _scale_features(zx, mean, indices)
    scale_fit = Ridge(alpha=0.6 * len(zx), solver="cholesky").fit(
        scale_train, np.log(residual**2 + 0.02)
    )
    log_variance = np.clip(
        np.reshape(scale_fit.predict(scale_train), (-1, zy.shape[1])), -6, 4
    )
    calibration = np.sqrt(
        np.maximum(np.mean(residual**2 * np.exp(-log_variance), axis=0), 1e-6)
    )

    rng = np.random.default_rng(seed)
    covariance = _covariance(zx, 0.001)
    latent_x = rng.standard_normal((2 * draws, zx.shape[1])) @ cholesky(covariance)
    locations = np.reshape(
        mean_fit.predict(_expanded_block(latent_x, indices)), (-1, zy.shape[1])
    )
    scales = calibration * np.exp(
        0.5
        * np.clip(
            np.reshape(
                scale_fit.predict(_scale_features(latent_x, locations, indices)),
                (-1, zy.shape[1]),
            ),
            -6,
            4,
        )
    )
    location, reference_location = np.split(locations, 2)
    scale, reference_scale = np.split(scales, 2)
    sample = location + scale * rng.standard_normal(location.shape)
    conditional = _conditional_log_density(sample, location, scale)
    marginal = np.empty(draws)
    block_size = max(1, min(128, 1_000_000 // (draws * zy.shape[1])))
    for start in range(0, draws, block_size):
        section = slice(start, start + block_size)
        density = _conditional_log_density(
            sample[section, None, :], reference_location, reference_scale
        )
        marginal[section] = logsumexp(density, axis=1) - np.log(draws)
    return float(np.mean(conditional - marginal))
