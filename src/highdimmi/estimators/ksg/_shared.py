"""Exact KSG counts for several scalar outcomes sharing the same vector block."""

import numpy as np
from numba import config, get_num_threads, njit, prange, set_num_threads
from scipy.special import digamma

from .._common import _rank_scores


@njit(parallel=True)
def _counts(x, y, probes, k):
    n, dimension = x.shape
    cases = y.shape[1]
    x_counts = np.empty((n, cases), dtype=np.int64)
    y_counts = np.empty_like(x_counts)
    for i in prange(n):
        best = np.full((cases, k), np.inf)
        partial = np.zeros(n)
        for j in range(n):
            if i == j:
                continue
            cutoff = 0.0
            for case in range(cases):
                cutoff = max(cutoff, best[case, k - 1])
            distance = 0.0
            for col in probes[i]:
                distance = max(distance, abs(x[i, col] - x[j, col]))
                if distance >= cutoff:
                    break
            if distance < cutoff:
                for col in range(dimension):
                    distance = max(distance, abs(x[i, col] - x[j, col]))
                    if distance >= cutoff:
                        break
            partial[j] = distance
            if distance >= cutoff:
                continue
            for case in range(cases):
                joint = max(distance, abs(y[i, case] - y[j, case]))
                if joint < best[case, k - 1]:
                    pos = k - 1
                    while pos > 0 and joint < best[case, pos - 1]:
                        best[case, pos] = best[case, pos - 1]
                        pos -= 1
                    best[case, pos] = joint

        # A truncated distance was already at least the largest radius then
        # in use. All radii only decrease, so it remains outside every ball.
        for case in range(cases):
            radius = best[case, k - 1]
            x_count, y_count = 0, 0
            for j in range(n):
                x_count += partial[j] < radius
                y_count += abs(y[i, case] - y[j, case]) < radius
            x_counts[i, case] = x_count
            y_counts[i, case] = y_count
    return x_counts, y_counts


def shared_ksg_scores(x, outcomes, *, k=3, workers=4):
    """Return exact KSG-1 estimates on a shared untied benchmark matrix."""
    xs = np.ascontiguousarray(_rank_scores(x, reject_ties=True))
    ys = np.ascontiguousarray(_rank_scores(outcomes, reject_ties=True))
    n_probes = min(xs.shape[1], 32)
    magnitude = np.abs(xs)
    probes = np.argpartition(magnitude, -n_probes, axis=1)[:, -n_probes:]
    order = np.argsort(-np.take_along_axis(magnitude, probes, axis=1), axis=1)
    probes = np.take_along_axis(probes, order, axis=1).astype(np.int32)
    previous_threads = get_num_threads()
    set_num_threads(min(workers, config.NUMBA_NUM_THREADS))
    try:
        x_counts, y_counts = _counts(xs, ys, probes, k)
    finally:
        set_num_threads(previous_threads)
    return (
        digamma(k)
        + digamma(len(xs))
        - np.mean(digamma(x_counts) + digamma(y_counts), axis=0)
    )
