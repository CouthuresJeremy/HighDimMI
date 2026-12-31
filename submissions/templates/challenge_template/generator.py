"""Minimal HighDimMI benchmark challenge template."""

from __future__ import annotations

import math
import numpy as np


def generate(
    n_samples: int = 20000,
    d_x: int = 1024,
    d_y: int = 1,
    seed: int = 41,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return deterministic (x, y, true_mi_nats)."""
    rng = np.random.default_rng(seed)
    rho = 0.7
    x = rng.standard_normal((n_samples, d_x))
    s = x.sum(axis=1, keepdims=True) / math.sqrt(d_x)
    y = rho * s + math.sqrt(1.0 - rho * rho) * rng.standard_normal((n_samples, d_y))
    # Apply monotone sinh warp to X; preserves exact population MI
    x_warped = np.sinh(0.4 * x)
    true_mi = -0.5 * math.log(1.0 - rho * rho)
    return x_warped, y, true_mi
