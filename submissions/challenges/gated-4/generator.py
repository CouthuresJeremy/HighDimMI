"""Gated Feature Selection: two hidden features choose which of four others drives Y."""

from __future__ import annotations

import math

import numpy as np

ACTIVE = 6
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
    rng = np.random.default_rng([seed, 3])
    # The active columns are random, so position carries no hint.
    a = x[:, rng.choice(d_x, ACTIVE, replace=False)]
    # Two gate signs choose which of the four remaining features drives Y.
    pick = 2 * (a[:, 0] > 0) + (a[:, 1] > 0)
    s = a[np.arange(n_samples), 2 + pick]
    y = RHO * s + math.sqrt(1 - RHO**2) * rng.standard_normal(n_samples)
    true_mi = -0.5 * math.log(1 - RHO**2)
    return x, y[:, None], true_mi
