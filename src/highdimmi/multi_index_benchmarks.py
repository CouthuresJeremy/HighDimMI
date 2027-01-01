"""Known-MI multi-index and hard-regime benchmark suite."""

import math

import numpy as np
from scipy.special import gammainc, ndtr, ndtri

from ._benchmark_data import dataset_rows
from .scalar_benchmarks import (
    FITTED_METHODS,
    METHODS,
    MODEL_METHODS,
    _compare_scalar_outcomes,
    _ksg_backend,
    _validate_comparison,
)

MULTI_INDEX_CASES = (
    "independent",
    "parity-2",
    "parity-3",
    "gated-4",
    "fold-tree-4",
    "digits-4",
    "radial-8",
    "correlated-anisotropic",
    "high-mi-channel",
)


def _bit_mi(flip):
    return float(math.log(2) + flip * math.log(flip) + (1 - flip) * math.log(1 - flip))


def _fold(z):
    return -ndtri(np.maximum(2 * ndtr(-np.abs(z)), 1e-300))


def _correlated_anisotropic_sample(n, width, seed, replicate):
    """Correlated power-law Gaussian X = (Z * sigma) Q^T with signal on a mid-variance mode."""
    rep_seed = seed + replicate
    z = np.random.default_rng([rep_seed, 99]).standard_normal((n, width))
    rng = np.random.default_rng([rep_seed, 6])
    q, r = np.linalg.qr(rng.standard_normal((width, width)))
    signs = np.where(np.diag(r) >= 0.0, 1.0, -1.0)
    q = q * signs
    sigma = (np.arange(1, width + 1, dtype=np.float64)) ** (-0.6)
    x = (z * sigma) @ q.T
    mode = min(63, width - 1)
    rho = 0.8
    y = rho * z[:, mode] + math.sqrt(1.0 - rho**2) * rng.standard_normal(n)
    truth = float(-0.5 * math.log(1.0 - rho**2))
    return x, y, truth


def _shared_outcomes(x, cases, seed, replicate):
    """Build exact-MI scalar outcomes on a shared Gaussian predictor matrix x."""
    n, width = x.shape
    rep_seed = seed + replicate
    outcomes = {}

    for case in cases:
        if case == "independent":
            rng = np.random.default_rng([rep_seed, 98])
            outcomes[case] = rng.standard_normal(n), 0.0
        elif case == "parity-2":
            if width < 2:
                raise ValueError("parity-2 needs at least 2 predictors.")
            rng = np.random.default_rng([rep_seed, 0])
            a = x[:, rng.choice(width, 2, replace=False)]
            bit = (np.prod(np.where(a > 0, 1, -1), axis=1) > 0).astype(int)
            sent = bit ^ (rng.random(n) < 0.05)
            outcomes[case] = (sent + rng.random(n)) / 2, _bit_mi(0.05)
        elif case == "parity-3":
            if width < 3:
                raise ValueError("parity-3 needs at least 3 predictors.")
            rng = np.random.default_rng([rep_seed, 1])
            a = x[:, rng.choice(width, 3, replace=False)]
            bit = (np.prod(np.where(a > 0, 1, -1), axis=1) > 0).astype(int)
            sent = bit ^ (rng.random(n) < 0.05)
            outcomes[case] = (sent + rng.random(n)) / 2, _bit_mi(0.05)
        elif case == "radial-8":
            if width < 8:
                raise ValueError("radial-8 needs at least 8 predictors.")
            rng = np.random.default_rng([rep_seed, 2])
            frame, _ = np.linalg.qr(rng.standard_normal((width, 8)))
            a = x @ frame
            uniform = gammainc(4.0, (a**2).sum(axis=1) / 2.0)
            s = ndtri(np.clip(uniform, 1e-15, 1 - 1e-15))
            rho = 0.8
            y = rho * s + math.sqrt(1 - rho**2) * rng.standard_normal(n)
            outcomes[case] = y, float(-0.5 * math.log(1 - rho**2))
        elif case == "gated-4":
            if width < 6:
                raise ValueError("gated-4 needs at least 6 predictors.")
            rng = np.random.default_rng([rep_seed, 3])
            a = x[:, rng.choice(width, 6, replace=False)]
            gate = (a[:, 0] > 0).astype(int) * 2 + (a[:, 1] > 0).astype(int)
            s = a[np.arange(n), 2 + gate]
            rho = 0.8
            y = rho * s + math.sqrt(1 - rho**2) * rng.standard_normal(n)
            outcomes[case] = y, float(-0.5 * math.log(1 - rho**2))
        elif case == "fold-tree-4":
            if width < 4:
                raise ValueError("fold-tree-4 needs at least 4 predictors.")
            rng = np.random.default_rng([rep_seed, 4])
            a = x[:, rng.choice(width, 4, replace=False)]
            left = _fold((a[:, 0] + a[:, 1]) / math.sqrt(2))
            right = _fold((a[:, 2] + a[:, 3]) / math.sqrt(2))
            s = _fold((left + right) / math.sqrt(2))
            rho = 0.8
            y = rho * s + math.sqrt(1 - rho**2) * rng.standard_normal(n)
            outcomes[case] = y, float(-0.5 * math.log(1 - rho**2))
        elif case == "digits-4":
            if width < 4:
                raise ValueError("digits-4 needs at least 4 predictors.")
            rng = np.random.default_rng([rep_seed, 5])
            frame, _ = np.linalg.qr(rng.standard_normal((width, 4)))
            bits = ((x @ frame) > 0).astype(int)
            sent = bits ^ (rng.random((n, 4)) < 0.15)
            weights = 1 << np.arange(3, -1, -1)
            code = sent @ weights
            outcomes[case] = (code + rng.random(n)) / 16.0, 4.0 * _bit_mi(0.15)
        elif case == "high-mi-channel":
            rng = np.random.default_rng([rep_seed, 7])
            s = x.sum(axis=1) / math.sqrt(width)
            target_mi = 3.0
            noise_std = math.exp(-target_mi)
            rho = math.sqrt(-math.expm1(-2.0 * target_mi))
            y = rho * s + noise_std * rng.standard_normal(n)
            outcomes[case] = y, target_mi
        else:
            raise ValueError(f"Unknown multi-index case: {case}")
    return outcomes


def multi_index_datasets(n, width, repeats, seed, cases):
    """Yield the replicate, X, and labeled outcomes for each group sharing X."""
    separate = ("correlated-anisotropic",)
    shared = tuple(case for case in cases if case not in separate)
    groups = ((shared,) if shared else ()) + tuple(
        (case,) for case in cases if case in separate
    )

    for replicate in range(repeats):
        for group in groups:
            if group == ("correlated-anisotropic",):
                x, y, truth = _correlated_anisotropic_sample(n, width, seed, replicate)
                outcomes = {"correlated-anisotropic": (y, truth)}
            else:
                x = np.random.default_rng([seed + replicate, 99]).standard_normal((n, width))
                outcomes = _shared_outcomes(x, group, seed, replicate)
            yield replicate, x, outcomes


def run_multi_index_benchmarks(
    n=20_000,
    width=1024,
    *,
    repeats=2,
    seed=41,
    folds=3,
    threads=4,
    methods=MODEL_METHODS,
    cases=MULTI_INDEX_CASES,
    ksg_backend="auto",
    datasets_only=False,
):
    """Compare all continuous estimators on multi-index and hard-regime challenges."""
    methods, cases = tuple(methods), tuple(cases)
    _validate_comparison(
        n, width, repeats, folds, threads, methods, datasets_only=datasets_only
    )
    if not cases or len(set(cases)) != len(cases) or set(cases) - set(MULTI_INDEX_CASES):
        raise ValueError("Benchmark cases must be distinct supported multi-index cases.")
    ksg = _ksg_backend(ksg_backend) if "ksg" in methods and not datasets_only else None
    baseline = tuple(method for method in methods if method in METHODS)
    fitted = tuple(method for method in methods if method in FITTED_METHODS)
    passes = tuple(selected for selected in (baseline, fitted) if selected)

    for replicate, x, outcomes in multi_index_datasets(n, width, repeats, seed, cases):
        if datasets_only:
            yield from dataset_rows(x, outcomes, replicate=replicate, seed=seed)
            continue
        for selected in passes:
            for case, method, backend, truth, estimate in _compare_scalar_outcomes(
                x,
                outcomes,
                methods=selected,
                shared_ksg=ksg if "ksg" in selected else None,
                fold_seed=seed + replicate,
                folds=folds,
                threads=threads,
            ):
                yield {
                    "case": case,
                    "replicate": replicate,
                    "seed": seed,
                    "n_samples": n,
                    "x_features": width,
                    "y_features": 1,
                    "method": method,
                    "backend": backend,
                    "true_mi_nats": truth,
                    "mi_nats": estimate,
                    "error_nats": estimate - truth,
                }
