"""KSG-1 mutual information on continuous normal scores."""

from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike
from scipy.spatial import cKDTree
from scipy.special import digamma

from .._common import _normal_scores


def ksg_mi(x: ArrayLike, y: ArrayLike, *, k: int = 3, workers: int = 1) -> float:
    """Estimate continuous MI with KSG-1 on untied normal scores, in nats."""
    x_scores, y_scores = _normal_scores(x, y, reject_ties=True)
    n = len(x_scores)
    if isinstance(k, bool) or not isinstance(k, Integral) or not 1 <= k < n:
        raise ValueError("KSG requires an integer k with 1 <= k < the number of pairs.")
    if x_scores.shape[1] == 0 or y_scores.shape[1] == 0:
        return 0.0

    joint = np.column_stack((x_scores, y_scores))
    distances, _ = cKDTree(joint).query(joint, k=[k + 1], p=np.inf, workers=workers)
    # Exclude points on the joint radius. Marginal counts include the query row,
    # which supplies the +1 in each of the two digamma terms.
    radii = np.nextafter(distances[:, 0], 0)
    x_counts = cKDTree(x_scores).query_ball_point(
        x_scores, radii, p=np.inf, return_length=True, workers=workers
    )
    y_counts = cKDTree(y_scores).query_ball_point(
        y_scores, radii, p=np.inf, return_length=True, workers=workers
    )
    return float(
        digamma(k) + digamma(n) - np.mean(digamma(x_counts) + digamma(y_counts))
    )
