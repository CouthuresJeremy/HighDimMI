"""Training-fold ranks and scoring shared by the vector–scalar estimators."""

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtri
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

from ._common import _paired_rows


def _empirical_quantiles(sorted_values, values):
    n = len(sorted_values)
    left = np.searchsorted(sorted_values, values, side="left")
    right = np.searchsorted(sorted_values, values, side="right")
    return np.clip((left + right) / (2 * n), 0.5 / n, 1 - 0.5 / n)


def _normal_design(x_train, x_test):
    training = np.empty(x_train.shape, dtype=np.float32, order="F")
    heldout = np.empty(x_test.shape, dtype=np.float32, order="F")
    for column in range(x_train.shape[1]):
        order = np.argsort(x_train[:, column], kind="stable")
        reference = x_train[order, column]
        n = len(reference)
        boundaries = np.r_[0, np.flatnonzero(reference[1:] != reference[:-1]) + 1, n]
        midpoints = (boundaries[:-1] + boundaries[1:]) / (2 * n)
        training[order, column] = np.repeat(
            ndtri(np.clip(midpoints, 0.5 / n, 1 - 0.5 / n)), np.diff(boundaries)
        )
        heldout[:, column] = ndtri(_empirical_quantiles(reference, x_test[:, column]))
    return training, heldout


def _scalar_blocks(x, y, minimum):
    x, y = _paired_rows(x, y, minimum=minimum)
    if y.shape[1] > 1:
        if x.shape[1] > 1:
            raise ValueError(
                "A vector–scalar estimator requires one single-column block."
            )
        x, y = y, x
    for rows in (x, y):
        if rows.dtype.kind not in "iuf" or not np.isfinite(rows).all():
            raise ValueError("Continuous inputs must be finite real numbers.")
    return x, y[:, 0]


def _design_folds(x, *, folds, seed):
    splitter = KFold(n_splits=folds, shuffle=True, random_state=seed)
    rng = np.random.default_rng(seed)
    for train, test in splitter.split(x):
        train = rng.permutation(train)
        x_train = x[train]
        informative = np.any(x_train != x_train[0], axis=0)
        x_train, x_test = _normal_design(
            x_train[:, informative], x[test][:, informative]
        )
        yield train, test, x_train, x_test


def _score_designs(designs, y, score_fold):
    scores = np.empty(len(y))
    for train, test, x_train, x_test in designs:
        if x_train.shape[1] == 0 or np.all(y[train] == y[train[0]]):
            scores[test] = 0
            continue
        reference = np.sort(y[train])
        scores[test] = score_fold(
            x_train,
            x_test,
            _empirical_quantiles(reference, y[train]),
            _empirical_quantiles(reference, y[test]),
        )
    return float(scores.mean())


def _cross_fitted_score(x, y, score_fold, *, folds, seed, reject_ties=False):
    x, y = _scalar_blocks(x, y, minimum=max(8, 2 * folds))
    if reject_ties:
        # Tied ranks are not uniform, so a flexible density gains log score by
        # learning their positions, even when X carries no information.
        distinct = len(np.unique(y))
        if 1 < distinct < len(y):
            raise ValueError(
                f"This estimator requires a continuous scalar outcome without repeated "
                f"values; got {distinct} distinct values in {len(y)} rows."
            )
    return _score_designs(_design_folds(x, folds=folds, seed=seed), y, score_fold)


def _cosine_basis(u, size):
    return np.sqrt(2) * np.cos(np.pi * u[:, None] * np.arange(1, size + 1))


def _strongest_columns(features, target, maximum):
    centered = features - features.mean(axis=0)
    norm = np.sqrt(np.einsum("ij,ij->j", centered, centered))
    correlation = np.divide(
        np.max(np.abs(centered.T @ target), axis=1),
        norm,
        out=np.zeros_like(norm),
        where=norm > 0,
    )
    return np.argsort(-correlation, kind="stable")[:maximum]


def _conditional_context(x_train, x_test, u_train):
    """Learn supervised features before fitting or calibrating either density."""
    discovery_end = len(u_train) // 2
    fit_end = len(u_train) - max(1, len(u_train) // 8)
    discovery = x_train[:discovery_end]
    target = _cosine_basis(u_train[:discovery_end], 6).astype(np.float32)
    target_centered = target - target.mean(axis=0)
    folded_discovery = np.abs(discovery)
    folded = _strongest_columns(folded_discovery, target_centered, maximum=6)
    raw = _strongest_columns(discovery, target_centered, maximum=6)
    model = Ridge(alpha=0.20 * len(discovery), solver="cholesky").fit(
        np.column_stack((discovery, folded_discovery[:, folded])), target
    )

    contexts = []
    for rows in (x_train[discovery_end:fit_end], x_train[fit_end:], x_test):
        folded_values = np.abs(rows[:, folded])
        projection = model.predict(np.column_stack((rows, folded_values)))
        contexts.append(np.column_stack((projection, rows[:, raw], folded_values)))

    mean = contexts[0].mean(axis=0)
    scale = np.maximum(contexts[0].std(axis=0), 1e-5)
    design = []
    for context in contexts:
        z = np.clip((context - mean) / scale, -5, 5).astype(np.float64)
        design.append(np.column_stack((np.ones(len(z)), z, z**2 / 3)))
    return design, u_train[discovery_end:fit_end], u_train[fit_end:]


def _calibrated_log_density(calibration_density, heldout_density):
    """Choose a density–uniform mixture weight using calibration rows only."""
    delta = calibration_density - 1

    def derivative(weight):
        return np.mean(delta / (1 + weight * delta))

    if derivative(0) <= 0:
        weight = 0.0
    elif derivative(1) >= 0:
        weight = 1.0
    else:
        weight = brentq(derivative, 0, 1)
    return np.log1p(weight * (heldout_density - 1))
