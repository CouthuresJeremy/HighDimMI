"""Seeded benchmarks against analytically known mutual information."""

import numpy as np
from scipy.special import entr, ndtr

from ._benchmark_data import dataset_rows

from .estimators import (
    SCREENED_MIN_PAIRS,
    discrete_mi,
    gaussian_copula_mi,
    ksg_mi,
    screened_copula_mi,
    shannon_mi,
)


def _continuous_sample(rng, n, dimension, case):
    x = rng.standard_normal((n, dimension))
    y = rng.standard_normal((n, dimension))
    if case == "independent":
        return x, y, 0.0

    rho = 0.7
    noise_scale = np.sqrt(1 - rho**2)
    truth = float(-0.5 * np.log1p(-(rho**2)))
    if case == "distributed-channel":
        # Replace Y's projection onto the unit all-ones vector by a Gaussian
        # channel output. This distributes each cross-block entry to rho / d.
        scale = np.sqrt(dimension)
        x_projection = x.sum(axis=1) / scale
        y_projection = y.sum(axis=1) / scale
        y += ((rho * x_projection + (noise_scale - 1) * y_projection) / scale)[:, None]
        return np.exp(x), y, truth

    signal = x[:, 0].copy()
    if case == "nonmonotone":
        # |X_0| determines the Gaussian signal. Its independent sign makes
        # rank correlation with Y_0 zero in the population.
        x[:, 0] = rng.choice((-1, 1), size=n) * ndtr(signal)
    else:
        # A monotone marginal transform leaves the Gaussian-channel MI intact.
        x[:, 0] = np.exp(signal)

    y[:, 0] = rho * signal + noise_scale * y[:, 0]
    return x, y, truth


def _discrete_sample(rng, n, kind):
    if kind == "discrete-categorical":
        labels = np.array(["blue", "green", "red"])
        transition = np.array([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]])
    else:
        labels = np.arange(3)
        transition = np.array([[0.8, 0.2, 0], [0.2, 0.6, 0.2], [0, 0.2, 0.8]])

    joint = transition / len(labels)
    truth = float(
        entr(joint.sum(axis=1)).sum()
        + entr(joint.sum(axis=0)).sum()
        - entr(joint).sum()
    )
    states = rng.choice(joint.size, size=n, p=joint.ravel())
    x, y = np.divmod(states, len(labels))
    return labels[x], labels[y], truth


def _summarize(kind, case, n, dimension, method, truth, estimates):
    errors = np.asarray(estimates) - truth
    return {
        "kind": kind,
        "case": case,
        "n_samples": n,
        "features_per_side": dimension,
        "method": method,
        "repeats": len(estimates),
        "true_mi_nats": truth,
        "mean_mi_nats": float(np.mean(estimates)),
        "bias_nats": float(errors.mean()),
        "sd_nats": float(np.std(estimates, ddof=1)),
        "rmse_nats": float(np.sqrt(np.mean(errors**2))),
    }


def run_benchmarks(sample_sizes, dimensions, *, repeats=8, seed=0, datasets_only=False):
    """Return one summary per scenario, sample size, dimension and estimator."""
    sample_sizes, dimensions = tuple(sample_sizes), tuple(dimensions)
    if not sample_sizes or min(sample_sizes) < 4:
        raise ValueError("Benchmark sample sizes must be at least 4 for KSG with k=3.")
    if not dimensions or min(dimensions) < 1:
        raise ValueError("Benchmark dimensions must be positive.")
    if repeats < 2:
        raise ValueError("At least two repeats are required to report variability.")

    rng = np.random.default_rng(seed)
    distributed_rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    results = []
    for n in sample_sizes:
        estimators = {"copula": gaussian_copula_mi, "ksg": ksg_mi}
        if n >= SCREENED_MIN_PAIRS:
            estimators["screened"] = screened_copula_mi
        for dimension in dimensions:
            cases = ["independent", "gaussian-channel", "nonmonotone"]
            if dimension > 1:
                cases.append("distributed-channel")
            for case in cases:
                sample_rng = distributed_rng if case == "distributed-channel" else rng
                estimates = {method: [] for method in estimators}
                for replicate in range(repeats):
                    x, y, truth = _continuous_sample(sample_rng, n, dimension, case)
                    if datasets_only:
                        results.extend(
                            dataset_rows(
                                x, {case: (y, truth)}, replicate=replicate, seed=seed
                            )
                        )
                        continue
                    for method, estimate in estimators.items():
                        estimates[method].append(estimate(x, y))
                if datasets_only:
                    continue
                for method, values in estimates.items():
                    results.append(
                        _summarize(
                            "continuous-ordinal",
                            case,
                            n,
                            dimension,
                            method,
                            truth,
                            values,
                        )
                    )

        for kind in ("discrete-categorical", "discrete-ordinal"):
            plugin, shannon = [], []
            for replicate in range(repeats):
                x, y, truth = _discrete_sample(rng, n, kind)
                if datasets_only:
                    results.extend(
                        dataset_rows(
                            x,
                            {"three-state-channel": (y, truth)},
                            replicate=replicate,
                            seed=seed,
                            kind=kind,
                        )
                    )
                    continue
                plugin.append(discrete_mi(x, y))
                shannon.append(shannon_mi(x, y))
            if datasets_only:
                continue
            results.append(
                _summarize(kind, "three-state-channel", n, 1, "plugin", truth, plugin)
            )
            results.append(
                _summarize(kind, "three-state-channel", n, 1, "shannon", truth, shannon)
            )
    return results
