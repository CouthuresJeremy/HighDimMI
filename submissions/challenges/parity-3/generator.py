"""Three-Feature Parity: Y depends on the sign of a product of three hidden features."""

from __future__ import annotations

import math

import numpy as np

ACTIVE = 3
FLIP = 0.05


def _bit_mi(flip: float) -> float:
    """MI of a fair bit sent through a binary symmetric channel."""
    return math.log(2) + flip * math.log(flip) + (1 - flip) * math.log(1 - flip)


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
    rng = np.random.default_rng([seed, 1])
    # The active columns are random, so position carries no hint.
    a = x[:, rng.choice(d_x, ACTIVE, replace=False)]
    bit = (np.prod(np.where(a > 0, 1, -1), axis=1) > 0).astype(int)
    sent = bit ^ (rng.random(n_samples) < FLIP)
    y = (sent + rng.random(n_samples)) / 2
    true_mi = _bit_mi(FLIP)
    return x, y[:, None], true_mi
