"""Four Hidden Digits: four hidden dense directions each control one binary digit of Y."""

from __future__ import annotations

import math

import numpy as np

ACTIVE = 4
FLIP = 0.15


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
    rng = np.random.default_rng([seed, 5])
    # A random orthonormal frame spreads the active subspace over every column.
    frame, _ = np.linalg.qr(rng.standard_normal((d_x, ACTIVE)))
    a = x @ frame
    bits = (a > 0).astype(int)
    sent = bits ^ (rng.random(bits.shape) < FLIP)
    # The four received bits are the leading binary digits of Y.
    code = sent @ (1 << np.arange(ACTIVE)[::-1])
    y = (code + rng.random(n_samples)) / 2**ACTIVE
    true_mi = ACTIVE * _bit_mi(FLIP)
    return x, y[:, None], true_mi
