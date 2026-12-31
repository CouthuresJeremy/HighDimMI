"""Cross-fitted rank screening and Gaussian-copula scoring."""

import numpy as np
from numpy.typing import ArrayLike

from .._common import _continuous_rows, _rank_scores

SCREENED_MIN_PAIRS = 8


def _standardize(scores):
    centered = scores - scores.mean(axis=0)
    scale = np.sqrt(np.mean(centered**2, axis=0))
    return np.divide(centered, scale, out=np.zeros_like(centered), where=scale > 0)


def _screening_features(rows):
    scores = _rank_scores(rows)
    folded = _rank_scores(np.abs(scores))
    return _standardize(np.column_stack((scores, folded)))


def _selected_score(rows, selected):
    column_count = rows.shape[1]
    scores = _rank_scores(rows[:, selected % column_count])
    if selected >= column_count:
        scores = _rank_scores(np.abs(scores))
    return _standardize(scores)


def _heldout_pair_score(x, y, cross_correlation, training_size):
    absolute = np.abs(cross_correlation)
    best_xy = np.unravel_index(absolute.argmax(), absolute.shape)
    best_yx = np.unravel_index(absolute.T.argmax(), absolute.T.shape)[::-1]
    # Average the two possible tie-breaks to make the score symmetric in X and Y.
    scores = []
    for i, j in {best_xy, best_yx}:
        x_score = _selected_score(x, i)
        y_score = _selected_score(y, j)
        if not x_score.any() or not y_score.any():
            scores.append(0.0)
            continue

        limit = 1 - 1 / training_size
        rho = np.clip(cross_correlation[i, j], -limit, limit)
        variance = 1 - rho**2
        # Mean log ratio of the trained bivariate Gaussian to independent
        # standard normals. Both held-out score vectors have unit variance.
        heldout_correlation = np.mean(x_score * y_score)
        scores.append(
            -0.5 * np.log1p(-(rho**2)) + rho * (heldout_correlation - rho) / variance
        )
    return float(np.mean(scores))


def _screened_scores(x_rows, outcomes, *, seed):
    """Share predictor-side rank screening across outcomes on the same rows."""
    n = len(x_rows)
    permutation = np.random.default_rng(seed).permutation(n)
    folds = np.array_split(permutation, min(4, n // 4))
    weighted_scores = dict.fromkeys(outcomes, 0.0)
    for heldout in folds:
        training = np.ones(n, dtype=bool)
        training[heldout] = False
        x_train = _screening_features(x_rows[training])
        x_heldout = x_rows[heldout]
        for case, y_rows in outcomes.items():
            y_train = _screening_features(y_rows[training])
            cross_correlation = (x_train.T @ y_train) / len(x_train)
            score = _heldout_pair_score(
                x_heldout, y_rows[heldout], cross_correlation, len(x_train)
            )
            weighted_scores[case] += len(heldout) * score
    return {case: max(0.0, score / n) for case, score in weighted_scores.items()}


def screened_copula_mi(x: ArrayLike, y: ArrayLike, *, seed: int = 0) -> float:
    """Estimate MI carried by a screened cross-block feature pair, in nats.

    Cross-fitting separates pair selection and Gaussian model fitting from
    likelihood scoring. Folded ranks also screen for magnitude dependence.
    This estimates signal carried by one transformed pair per fold.
    """
    x_rows, y_rows = _continuous_rows(x, y, minimum=SCREENED_MIN_PAIRS)
    if x_rows.shape[1] == 0 or y_rows.shape[1] == 0:
        return 0.0
    return _screened_scores(x_rows, {0: y_rows}, seed=seed)[0]
