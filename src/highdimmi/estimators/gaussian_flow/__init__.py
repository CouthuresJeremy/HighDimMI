"""Separate invertible block flows with a joint Gaussian latent distribution."""

import numpy as np
from scipy.linalg import solve

from .._common import _continuous_rows
from ..gaussian import _covariance, _gaussian_information, _standardize


def _tail_flow(rows):
    """Select coordinatewise asinh maps by Gaussian profile likelihood."""
    rows = np.asarray(rows, dtype=float)
    center = rows.mean(axis=0)
    scale = np.maximum(rows.std(axis=0), np.finfo(float).eps)
    raw = (rows - center) / scale
    best = raw.copy()
    best_loss = np.log(np.maximum(raw.var(axis=0), np.finfo(float).tiny)) / 2
    for strength in (0.25, 0.75, 1.5):
        shifted = strength * raw
        transformed = np.arcsinh(shifted) / strength
        variance = np.maximum(transformed.var(axis=0), np.finfo(float).tiny)
        loss = (np.log(variance) + np.log1p(shifted**2).mean(axis=0)) / 2
        improved = loss < best_loss
        best[:, improved] = transformed[:, improved]
        best_loss[improved] = loss[improved]
    return best


def _block_flow(rows):
    """Use a volume-preserving additive coupling before the scalar tail maps."""
    transformed = _standardize(rows)
    anchors = min(8, transformed.shape[1] - 1)
    if anchors:
        features = np.clip(transformed[:, :anchors], -8, 8) ** 2
        features -= features.mean(axis=0)
        gram = features.T @ features
        gram.flat[:: len(gram) + 1] += 0.01 * len(rows)
        weights = solve(gram, features.T @ transformed[:, anchors:], assume_a="pos")
        transformed[:, anchors:] -= features @ weights
    return _tail_flow(transformed)


def gaussian_flow_mi(x, y, *, ridge=0.001):
    """Fit separate block flows and compute exact Gaussian latent MI."""
    if not np.isfinite(ridge) or ridge <= 0:
        raise ValueError("Gaussian covariance ridge must be positive and finite.")
    x, y = _continuous_rows(x, y)
    if not x.shape[1] or not y.shape[1]:
        return 0.0
    rows = np.column_stack((_standardize(_block_flow(x)), _standardize(_block_flow(y))))
    return _gaussian_information(_covariance(rows, ridge), x.shape[1])
