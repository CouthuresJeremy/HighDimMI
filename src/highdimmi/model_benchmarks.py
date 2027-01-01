"""Known-MI tests for analytical and numerical fitted-density estimators."""

import numpy as np
from scipy.special import ndtr, ndtri, xlogy
from ._benchmark_data import dataset_rows
from .noise_benchmarks import _t_entropy
from .scalar_benchmarks import (
    CASES as SCALAR_CASES,
    FITTED_METHODS,
    METHODS,
    MODEL_METHODS,
    _compare_scalar_outcomes,
    _ksg_backend,
    _outcome,
    _validate_comparison,
)

MODEL_CASES = (
    *SCALAR_CASES,
    "separate-shear",
    "student-t-model",
    "label-mixture",
    "local-copulas",
    "rare-labels",
)


def _label_truth(k, fraction):
    diagonal = fraction + (1 - fraction) / k
    return float(xlogy(diagonal, k * diagonal) + xlogy(1 - diagonal, 1 - fraction))


def _model_samples(n, width, case, seed, replicate):
    x_rng = np.random.default_rng(np.random.SeedSequence([seed, replicate, 0]))
    x = x_rng.standard_normal((n, width))
    if case in SCALAR_CASES:
        return x, *_outcome(x, case, seed, replicate)

    rng = np.random.default_rng(
        np.random.SeedSequence([seed, replicate, MODEL_CASES.index(case) + 1])
    )
    if case == "separate-shear":
        rho = 0.8
        y = rho * x[:, -1] + np.sqrt(1 - rho**2) * rng.standard_normal(n)
        if width == 1:
            x[:, 0] = np.sinh(x[:, 0])
        else:
            x[:, -1] += 1.5 * (x[:, 0] ** 2 - 1)
        return x, y, float(-0.5 * np.log1p(-(rho**2)))

    if case == "student-t-model":
        rho, df = 0.6, 3
        scale = np.sqrt(df / rng.chisquare(df, n))
        y = (rho * x[:, -1] + np.sqrt(1 - rho**2) * rng.standard_normal(n)) * scale
        truth = (
            _t_entropy(width, df)
            + _t_entropy(1, df)
            - _t_entropy(width + 1, df, np.log1p(-(rho**2)))
        )
        return x * scale[:, None], y, float(truth)

    if case == "local-copulas":
        k, fraction, rho = 2, 0.6, 0.85
        u = ndtr(x[:, -1]) * k
        a = u.astype(int)
        b = np.where(rng.random(n) < fraction, a, rng.integers(k, size=n))
        local_x = ndtri(u - a)
        signs = 1 - 2 * a
        local_y = signs * rho * local_x + np.sqrt(1 - rho**2) * rng.standard_normal(n)
        return (
            x,
            (b + ndtr(local_y)) / k,
            _label_truth(k, fraction) - 0.5 * np.log1p(-(rho**2)),
        )

    k, fraction = (6, 0.75) if case == "label-mixture" else (100_000, 0.01)
    a = (ndtr(x[:, -1]) * k).astype(int)
    b = np.where(rng.random(n) < fraction, a, rng.integers(k, size=n))
    return x, (b + rng.random(n)) / k, _label_truth(k, fraction)


def model_datasets(n, width, repeats, seed, cases):
    """Yield the replicate, X, and labeled outcomes for each group sharing X."""
    separate = ("separate-shear", "student-t-model")
    shared = tuple(case for case in cases if case not in separate)
    groups = ((shared,) if shared else ()) + tuple(
        (case,) for case in cases if case in separate
    )
    for replicate in range(repeats):
        for group in groups:
            outcomes = {}
            for case in group:
                x, y, truth = _model_samples(n, width, case, seed, replicate)
                outcomes[case] = y, truth
            yield replicate, x, outcomes


def run_model_benchmarks(
    n=20_000,
    width=1024,
    *,
    repeats=2,
    seed=41,
    folds=3,
    threads=4,
    methods=MODEL_METHODS,
    cases=MODEL_CASES,
    ksg_backend="auto",
    datasets_only=False,
):
    """Compare fitted models and existing estimators on the same wide samples."""
    methods, cases = tuple(methods), tuple(cases)
    _validate_comparison(
        n, width, repeats, folds, threads, methods, datasets_only=datasets_only
    )
    if not cases or len(set(cases)) != len(cases) or set(cases) - set(MODEL_CASES):
        raise ValueError("Benchmark cases must be distinct supported model cases.")
    ksg = _ksg_backend(ksg_backend) if "ksg" in methods and not datasets_only else None
    # Keep the published model command's baseline-first ordering across cases.
    baseline = tuple(method for method in methods if method in METHODS)
    fitted = tuple(method for method in methods if method in FITTED_METHODS)
    passes = tuple(selected for selected in (baseline, fitted) if selected)
    for replicate, x, outcomes in model_datasets(n, width, repeats, seed, cases):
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
