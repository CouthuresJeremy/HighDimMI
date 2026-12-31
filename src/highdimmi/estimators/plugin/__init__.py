"""Discrete MI from empirical joint and marginal frequencies."""

from math import log

from numpy.typing import ArrayLike

from .._common import _discrete_counts


def discrete_mi(x: ArrayLike, y: ArrayLike) -> float:
    """Estimate discrete MI in nats using observed joint state frequencies."""
    x_counts, y_counts, joint, n = _discrete_counts(x, y)
    return max(
        0.0,
        sum(
            count / n * log((count * n) / (x_counts[x_state] * y_counts[y_state]))
            for (x_state, y_state), count in joint.items()
        ),
    )
