"""Adaptive disjoint product-density partition estimator."""

from .._partitions import _adaptive_partition_mi, partition_model_mi

__all__ = ["partition_model_mi", "product_partition_mi"]


def product_partition_mi(x, y, *, regions=6, seed=0):
    """Estimate region-label MI with held-out probability fits."""
    return _adaptive_partition_mi(x, y, regions=regions, seed=seed, marginal=None)
