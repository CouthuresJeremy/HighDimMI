"""Matched Gaussian and sheared channels with low-dimensional vector outcomes."""

import math

import numpy as np

from ._low_dim_protocol import (
    PATTERNS, PREDICTORS, REPEATS, SAMPLES, SEED, SUITES, WIDTHS, conditions,
)


def channel(pattern, width, truth):
    """Return the signal and noise loadings on independent standard normals."""
    rank = width if pattern == "distributed" else 1
    rho = math.sqrt(-math.expm1(-2 * truth / rank))
    directions = np.eye(width, rank)
    if pattern == "redundant":
        directions[:] = 1 / math.sqrt(width)
    # Each informative direction has unit marginal variance. Orthogonal
    # directions carry only noise, including the unused single-channel outputs.
    projection = directions @ directions.T
    noise = np.eye(width) + (math.sqrt(1 - rho**2) - 1) * projection
    return rho * directions, noise


def shear(x, rank, *, inverse=False):
    """Change each signal coordinate using a disjoint, retained predictor."""
    result = x.copy()
    offset = 1.5 * (x[:, rank:2 * rank] ** 2 - 1)
    result[:, :rank] += -offset if inverse else offset
    return result


def datasets(pattern, seed=SEED, *, n=SAMPLES, x_width=PREDICTORS, repeats=REPEATS):
    """Yield matched arrays for the common fingerprint and submission runners."""
    if x_width < 2 * max(WIDTHS) or n < 1 or repeats < 1:
        raise ValueError("Require at least 16 predictors and positive samples and repeats.")
    cases = tuple(conditions(pattern))
    for replicate in range(repeats):
        rng = np.random.default_rng([seed, replicate, PATTERNS.index(pattern)])
        x = rng.standard_normal((n, x_width))
        outcomes = {"gaussian": {}, "shear": {}}
        rank = max(WIDTHS) if pattern == "distributed" else 1
        for width in WIDTHS:
            noise = rng.standard_normal((n, width))
            for case, size, truth in cases:
                if size != width or not case.startswith("gaussian"):
                    continue
                signal, residual = channel(pattern, width, truth)
                y = x[:, :signal.shape[1]] @ signal.T + noise @ residual.T
                outcomes["gaussian"][case] = (y, truth)
                outcomes["shear"][case.replace("gaussian", "shear")] = (y, truth)
        # Permute predictor positions identically for the matched families.
        order = rng.permutation(x_width)
        yield replicate, x[:, order], outcomes["gaussian"]
        yield replicate, shear(x, rank)[:, order], outcomes["shear"]
