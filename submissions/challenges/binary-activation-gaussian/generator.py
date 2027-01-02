"""Submission wrapper: Binary Threshold Activation with Gaussian Feature."""

from highdimmi.activation_benchmarks import generate_activation_case


def generate(n_samples=20_000, d_x=1024, d_y=1, seed=41):
    """Return deterministic (x, y, population_mi_nats)."""
    return generate_activation_case("binary-activation-gaussian", n_samples, d_x, d_y, seed)
