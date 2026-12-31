"""Discrete MI from empirical Shannon entropies."""

from math import fsum, log

from numpy.typing import ArrayLike

from .._common import _discrete_counts


def shannon_mi(x: ArrayLike, y: ArrayLike) -> float:
    """Compute H(X) + H(Y) - H(X,Y) from empirical frequencies, in nats."""
    x_counts, y_counts, joint, n = _discrete_counts(x, y)
    x_entropy, y_entropy, joint_entropy = (
        -fsum((count / n) * log(count / n) for count in counts.values())
        for counts in (x_counts, y_counts, joint)
    )
    return max(0.0, x_entropy + y_entropy - joint_entropy)
