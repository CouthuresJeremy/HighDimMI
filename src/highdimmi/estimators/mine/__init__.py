"""Held-out Donsker–Varadhan mutual-information neural estimator."""

import numpy as np
from scipy.special import logsumexp, softmax

from .._common import _continuous_rows, _training_standardize
from .._conditional_features import _expanded_block, _select_nonlinear


def _train_critic(x, y, epochs, batch_size, hidden, rng):
    wx = (rng.standard_normal((x.shape[1], hidden)) / np.sqrt(x.shape[1])).astype(
        np.float32
    )
    wy = (rng.standard_normal((y.shape[1], hidden)) / np.sqrt(y.shape[1])).astype(
        np.float32
    )
    bias = np.zeros(hidden, dtype=np.float32)
    output = np.zeros(hidden, dtype=np.float32)
    parameters = (wx, wy, bias, output)
    momentum = [np.zeros_like(value) for value in parameters]
    variance = [np.zeros_like(value) for value in parameters]
    step = 0
    for _ in range(epochs):
        order = rng.permutation(len(x))
        for start in range(0, len(x), batch_size):
            batch = order[start : start + batch_size]
            if len(batch) < 2:
                continue
            features, paired = x[batch], y[batch]
            shuffled = paired[rng.permutation(len(batch))]
            base = features @ wx + bias
            positive = np.tanh(base + paired @ wy)
            negative = np.tanh(base + shuffled @ wy)
            normalized = softmax(negative @ output)
            joint_grad = (1 - positive**2) * (output / len(batch))
            marginal_grad = -(1 - negative**2) * (normalized[:, None] * output)
            joined = joint_grad + marginal_grad
            gradients = (
                features.T @ joined,
                paired.T @ joint_grad + shuffled.T @ marginal_grad,
                joined.sum(axis=0),
                positive.mean(axis=0) - negative.T @ normalized,
            )
            step += 1
            for value, grad, first, second in zip(
                parameters, gradients, momentum, variance
            ):
                grad -= 1e-4 * value
                first *= 0.9
                first += 0.1 * grad
                second *= 0.999
                second += 0.001 * grad**2
                value += (
                    0.002
                    * (first / (1 - 0.9**step))
                    / (np.sqrt(second / (1 - 0.999**step)) + 1e-8)
                )
    return parameters


def mine_mi(x, y, *, epochs=16, batch_size=256, hidden=32, seed=0):
    """Fit a neural critic on training rows and score the DV objective on held-out pairs."""
    if (
        any(
            not isinstance(value, (int, np.integer))
            for value in (epochs, batch_size, hidden)
        )
        or min(epochs, hidden) < 1
        or batch_size < 2
    ):
        raise ValueError(
            "Use positive epochs and hidden units and a batch size of at least two."
        )
    x, y = _continuous_rows(x, y, minimum=16)
    if not x.shape[1] or not y.shape[1]:
        return 0.0
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(x))
    train, test = indices[: 3 * len(x) // 4], indices[3 * len(x) // 4 :]
    x, y = _training_standardize(x, train), _training_standardize(y, train)
    x_features = _select_nonlinear(x[train], y[train])
    y_features = _select_nonlinear(y[train], x[train])
    x, y = (
        _expanded_block(block, features).astype(np.float32)
        for block, features in ((x, x_features), (y, y_features))
    )
    wx, wy, bias, output = _train_critic(
        x[train], y[train], epochs, batch_size, hidden, rng
    )
    base = x[test] @ wx + bias
    paired = y[test] @ wy
    numerator = np.mean(np.tanh(base + paired) @ output)
    product_scores = np.concatenate(
        [np.tanh(base + paired[rng.permutation(len(test))]) @ output for _ in range(4)]
    )
    return float(numerator - (logsumexp(product_scores) - np.log(len(product_scores))))
