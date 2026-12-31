"""Hidden Radius: Y depends on the distance from the origin in a hidden 8-D subspace."""

from __future__ import annotations

import math

import numpy as np
from scipy.special import gammainc, ndtri

ACTIVE = 8
RHO = 0.8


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
    rng = np.random.default_rng([seed, 2])
    # A random orthonormal frame spreads the active subspace over every column.
    frame, _ = np.linalg.qr(rng.standard_normal((d_x, ACTIVE)))
    a = x @ frame
    # The chi-square CDF turns the squared radius into a uniform variable.
    uniform = gammainc(ACTIVE / 2, (a**2).sum(axis=1) / 2)
    s = ndtri(np.clip(uniform, 1e-15, 1 - 1e-15))
    y = RHO * s + math.sqrt(1 - RHO**2) * rng.standard_normal(n_samples)
    true_mi = -0.5 * math.log(1 - RHO**2)
    return x, y[:, None], true_mi
