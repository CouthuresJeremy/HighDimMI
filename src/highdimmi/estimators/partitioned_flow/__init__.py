"""Adaptive Gaussian copulas with invertible regional tail maps."""

from .._partitions import _adaptive_partition_mi


def partitioned_flow_mi(x, y, *, regions=6, seed=0):
    """Fit regional flows on the partition axes and evaluate analytical MI."""
    return _adaptive_partition_mi(x, y, regions=regions, seed=seed, marginal="flow")
