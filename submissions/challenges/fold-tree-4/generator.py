"""Folded Composition Tree: Y depends on a two-level tree of non-monotone functions."""

from __future__ import annotations

import math

import numpy as np
from scipy.special import ndtr, ndtri

ACTIVE = 4
RHO = 0.8


def _fold(z: np.ndarray) -> np.ndarray:
    """Map N(0, 1) to N(0, 1) two-to-one through the normal score of |z|."""
    return -ndtri(np.maximum(2 * ndtr(-np.abs(z)), 1e-300))


def generate(
    n_samples: int = 20000,
    d_x: int = 1024,
    d_y: int = 1,
    seed: int = 41,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return deterministic (x, y, true_mi_nats)."""
    if d_y != 1:
        raise ValueError("This challenge defines a scalar outcome (d_y = 1).")
    if d_x < ACTIVE:
        raise ValueError(f"This challenge needs at least {ACTIVE} predictors.")
    x = np.random.default_rng([seed, 99]).standard_normal((n_samples, d_x))
    rng = np.random.default_rng([seed, 4])
    # The active columns are random, so position carries no hint.
    a = x[:, rng.choice(d_x, ACTIVE, replace=False)]
    left = _fold((a[:, 0] + a[:, 1]) / 2**0.5)
    right = _fold((a[:, 2] + a[:, 3]) / 2**0.5)
    s = _fold((left + right) / 2**0.5)
    y = RHO * s + math.sqrt(1 - RHO**2) * rng.standard_normal(n_samples)
    true_mi = -0.5 * math.log(1 - RHO**2)
    return x, y[:, None], true_mi
