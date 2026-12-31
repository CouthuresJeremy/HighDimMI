"""Shared input validation, normal scores, and discrete state counts."""

from collections import Counter

import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata


def _paired_rows(x, y, *, dtype=None, minimum=1):
    arrays = []
    for data in (x, y):
        rows = np.asarray(data, dtype=dtype)
        if rows.ndim == 1:
            rows = rows[:, None]
        if rows.ndim != 2 or rows.shape[1] == 0:
            raise ValueError("X and Y must each have one or more feature columns.")
        arrays.append(rows)

    x_rows, y_rows = arrays
    if len(x_rows) != len(y_rows) or len(x_rows) < minimum:
        raise ValueError(
            f"X and Y need the same number of rows and at least {minimum} pairs."
        )
    return x_rows, y_rows


def _continuous_rows(x, y, *, minimum=2):
    arrays = _paired_rows(x, y, minimum=minimum)
    informative = []
    for rows in arrays:
        if rows.dtype.kind not in "iuf" or not np.isfinite(rows).all():
            raise ValueError("Continuous inputs must be finite real numbers.")
        informative.append(rows[:, np.any(rows != rows[0], axis=0)])
    return informative


def _rank_scores(rows, *, reject_ties=False):
    ranks = rankdata(rows, method="average", axis=0)
    if reject_ties and np.any(np.diff(np.sort(ranks, axis=0), axis=0) == 0):
        raise ValueError(
            "KSG requires untied continuous features after removing constants."
        )
    # Evaluate both tails from the same lower-tail scores so reversing a
    # feature's order also reflects its neighbor distances exactly.
    reflected = len(rows) + 1 - ranks
    lower_tail = ndtri((np.minimum(ranks, reflected) - 0.5) / len(rows))
    return np.where(ranks <= reflected, lower_tail, -lower_tail)


def _normal_scores(x, y, *, reject_ties=False):
    informative = _continuous_rows(x, y)
    if any(rows.shape[1] == 0 for rows in informative):
        return informative
    return [_rank_scores(rows, reject_ties=reject_ties) for rows in informative]


def _training_standardize(rows, training):
    reference = rows[training].astype(float)
    center = reference.mean(axis=0)
    scale = reference.std(axis=0)
    return (rows - center) / np.where(scale > 0, scale, 1.0)


def _discrete_counts(x, y):
    x_rows, y_rows = _paired_rows(x, y, dtype=object)
    for rows in (x_rows, y_rows):
        for value in rows.flat:
            if value is None or (
                isinstance(value, (float, np.floating)) and not np.isfinite(value)
            ):
                raise ValueError(
                    "Discrete inputs must have finite, non-missing labels."
                )

    try:
        x_states = [tuple(row) for row in x_rows]
        y_states = [tuple(row) for row in y_rows]
        x_counts = Counter(x_states)
        y_counts = Counter(y_states)
        joint = Counter(zip(x_states, y_states))
    except TypeError as error:
        raise ValueError("Discrete inputs must have hashable labels.") from error
    return x_counts, y_counts, joint, len(x_rows)
