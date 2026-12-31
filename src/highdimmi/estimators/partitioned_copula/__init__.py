"""Adaptive partitioning with region-specific Gaussian copulas."""

from .._partitions import _adaptive_partition_mi, partition_model_mi

__all__ = ["partition_model_mi", "partitioned_copula_mi"]


def partitioned_copula_mi(x, y, *, regions=6, seed=0):
    """Add regularized local Gaussian MI to adaptive region-label MI."""
    return _adaptive_partition_mi(x, y, regions=regions, seed=seed, marginal="copula")
