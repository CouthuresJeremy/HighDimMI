"""Empirical MI of a separate Cartesian quantile grid in each block."""

import numpy as np

from .._common import _continuous_rows


def _label_information(a, b):
    labels = np.column_stack((a, b))
    occupied, counts = np.unique(labels, axis=0, return_counts=True)
    x_counts = np.bincount(a)[occupied[:, 0]]
    y_counts = np.bincount(b)[occupied[:, 1]]
    return float((counts / len(a)) @ np.log(counts * (len(a) / x_counts) / y_counts))


def _grid_labels(rows, bins):
    edges = np.quantile(rows, np.arange(1, bins) / bins, axis=0)
    labels = np.column_stack(
        [
            np.searchsorted(edge, column, side="right")
            for edge, column in zip(edges.T, rows.T)
        ]
    )
    packed = (
        np.packbits(labels, axis=1)
        if bins == 2
        else labels.astype(np.min_scalar_type(bins - 1))
    )
    return np.unique(packed, axis=0, return_inverse=True)[1].reshape(-1)


def histogram_mi(x, y, *, bins=2):
    """Compute exact fitted histogram MI using only occupied cells."""
    if not isinstance(bins, (int, np.integer)) or bins < 2:
        raise ValueError("Use at least two histogram bins per feature.")
    x, y = _continuous_rows(x, y)
    if not x.shape[1] or not y.shape[1]:
        return 0.0
    return max(0.0, _label_information(_grid_labels(x, bins), _grid_labels(y, bins)))
