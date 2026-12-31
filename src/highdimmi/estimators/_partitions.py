"""Honest interval partitions and analytical MI for disjoint region models."""

import numpy as np
from scipy.linalg import solve
from sklearn.model_selection import KFold
from sklearn.tree import DecisionTreeRegressor

from ._common import _continuous_rows, _rank_scores, _training_standardize
from .gaussian_flow import _tail_flow


def partition_model_mi(weights, cross=None):
    """Evaluate exact MI from region weights and optional latent cross-covariances."""
    weights = np.asarray(weights, dtype=float)
    if (
        weights.ndim != 2
        or not weights.size
        or not np.isfinite(weights).all()
        or np.any(weights < 0)
        or not np.isclose(weights.sum(), 1)
    ):
        raise ValueError("Partition weights must form a finite probability matrix.")
    occupied = weights > 0
    joint = weights[occupied]
    row, column = np.nonzero(occupied)
    log_independent = np.log(weights.sum(axis=1)[row]) + np.log(
        weights.sum(axis=0)[column]
    )
    information = joint @ (np.log(joint) - log_independent)
    if cross is not None:
        cross = np.asarray(cross, dtype=float)
        if cross.ndim == 2:
            cross = cross[..., None, None]
        if (
            cross.ndim != 4
            or cross.shape[:2] != weights.shape
            or min(cross.shape[2:]) < 1
        ):
            raise ValueError("Provide one latent cross-covariance matrix per cell.")
        if not np.isfinite(cross[occupied]).all():
            raise ValueError("Occupied cells require finite cross-covariances.")
        singular = np.linalg.svd(cross[occupied], compute_uv=False)
        if np.any(singular >= 1):
            raise ValueError(
                "Local cross-covariance singular values must be below one."
            )
        information -= 0.5 * (joint @ np.log1p(-(singular**2)).sum(axis=1))
    return max(0.0, float(information))


def _descriptors(values, training):
    # First and second moments let the splitter find non-monotone and scale signals.
    values = np.clip(values[:, :4], -5, 5)
    targets = np.column_stack((values, values**2))
    return _training_standardize(targets, training)


def _candidate_axes(block, target):
    size, dimension = block.shape
    if dimension == 1:
        return np.ones((1, 1))
    raw = np.clip(block, -5, 5)
    folded = np.abs(raw)
    raw_corr = np.max(np.abs(raw.T @ target), axis=1)
    folded_corr = np.max(np.abs((folded - folded.mean(axis=0)).T @ target), axis=1)
    strongest = np.argsort(-np.maximum(raw_corr, folded_corr), kind="stable")[
        : min(4, dimension)
    ]
    axes = np.zeros((dimension, len(strongest)))
    axes[strongest, np.arange(len(strongest))] = 1
    gram = block.T @ block
    gram.flat[:: len(gram) + 1] += 0.2 * size
    coefficients = solve(gram, block.T @ target, assume_a="pos")
    norms = np.linalg.norm(coefficients, axis=0)
    return np.column_stack((axes, coefficients[:, norms > 0] / norms[norms > 0]))


def _fit_interval_partition(block, partner, discovery, regions):
    fit, validation = np.array_split(discovery, 2)
    target = _descriptors(partner, fit)
    candidates = _candidate_axes(block[fit], target[fit])
    projections = block @ candidates

    def tree(indices, column):
        return DecisionTreeRegressor(
            max_leaf_nodes=regions,
            min_samples_leaf=max(4, len(indices) // (2 * regions)),
            random_state=0,
        ).fit(projections[indices, column, None], target[indices])

    def loss(column):
        predicted = tree(fit, column).predict(projections[validation, column, None])
        return np.mean((predicted - target[validation]) ** 2)

    best = min(range(candidates.shape[1]), key=loss)
    model = tree(discovery, best).tree_
    thresholds = np.sort(model.threshold[model.children_left != model.children_right])
    return projections[:, best], thresholds


def _region_scores(values, labels, cuts, marginal):
    scores = np.empty_like(values)
    bounds = np.r_[-np.inf, cuts, np.inf]
    for label in np.unique(labels):
        mask = labels == label
        points = values[mask]
        if marginal == "copula":
            scores[mask] = _rank_scores(points)
        else:
            left, right = bounds[label : label + 2]
            if np.isfinite(left):
                points = np.log(np.maximum(points - left, np.finfo(float).eps))
            if np.isfinite(right):
                log_distance = np.log(
                    np.maximum(right - values[mask], np.finfo(float).eps)
                )
                points = points - log_distance if np.isfinite(left) else -log_distance
            scores[mask] = _tail_flow(points[:, None])[:, 0]
    return scores


def _fit_cells(x, y, xcuts, ycuts, marginal):
    a = np.searchsorted(xcuts, x, side="right")
    b = np.searchsorted(ycuts, y, side="right")
    counts = np.zeros((len(xcuts) + 1, len(ycuts) + 1))
    np.add.at(counts, (a, b), 1)
    mass = counts / len(x)
    weights = (counts + 16 * np.outer(mass.sum(axis=1), mass.sum(axis=0))) / (
        len(x) + 16
    )
    if marginal is None:
        return partition_model_mi(weights)

    zx, zy = _region_scores(x, a, xcuts, marginal), _region_scores(
        y, b, ycuts, marginal
    )
    cross = np.zeros_like(weights)
    for i, j in np.argwhere(counts >= 12):
        mask = (a == i) & (b == j)
        xs, ys = zx[mask], zy[mask]
        xc, yc = xs - xs.mean(), ys - ys.mean()
        scale = np.linalg.norm(xc) * np.linalg.norm(yc)
        if scale > 0:
            cross[i, j] = (xc @ yc / scale) * counts[i, j] / (counts[i, j] + 24)
    return partition_model_mi(weights, cross)


def _adaptive_partition_estimates(x, y, *, regions, seed, marginals):
    if not isinstance(regions, (int, np.integer)) or regions < 2:
        raise ValueError("Use at least two adaptive regions per block.")
    x, y = _continuous_rows(x, y, minimum=16)
    if not x.shape[1] or not y.shape[1]:
        return dict.fromkeys(marginals, 0.0)
    scores = {marginal: [] for marginal in marginals}
    for discovery, estimate in KFold(2, shuffle=True, random_state=seed).split(x):
        train_x = _training_standardize(x, discovery)
        train_y = _training_standardize(y, discovery)
        u, xcuts = _fit_interval_partition(train_x, train_y, discovery, regions)
        v, ycuts = _fit_interval_partition(train_y, u[:, None], discovery, regions)
        for marginal, values in scores.items():
            values.append(_fit_cells(u[estimate], v[estimate], xcuts, ycuts, marginal))
    return {marginal: float(np.mean(values)) for marginal, values in scores.items()}


def _adaptive_partition_mi(x, y, *, regions, seed, marginal):
    return _adaptive_partition_estimates(
        x, y, regions=regions, seed=seed, marginals=(marginal,)
    )[marginal]
