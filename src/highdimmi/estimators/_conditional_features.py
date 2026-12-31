"""Small supervised nonlinear feature expansions for high-dimensional models."""

import numpy as np


def _select_nonlinear(x, y):
    squared = np.square(np.clip(x, -6, 6))
    squared -= squared.mean(axis=0)
    y = np.clip(y[:, :4], -5, 5)
    target = np.column_stack((y, y**2))
    target -= target.mean(axis=0)
    norms = np.maximum(np.linalg.norm(squared, axis=0), 1e-8)
    strength = np.max(np.abs(squared.T @ target), axis=1) / norms
    return np.argsort(-strength, kind="stable")[: min(12, x.shape[1])]


def _expanded_block(rows, indices):
    clipped = np.clip(rows, -6, 6)
    return np.column_stack((clipped, clipped[:, indices] ** 2))
