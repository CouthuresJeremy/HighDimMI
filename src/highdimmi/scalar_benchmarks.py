"""Known-MI experiments for many continuous features and one scalar outcome."""

from functools import partial

import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr, ndtri
from threadpoolctl import threadpool_limits

from ._benchmark_data import dataset_rows

from .estimators import (
    flexcode_mi,
    gaussian_copula_mi,
    gaussian_flow_mi,
    gaussian_mi,
    gaussian_mixture_mi,
    histogram_mi,
    joint_flow_mi,
    ksg_mi,
    mine_mi,
    partitioned_copula_mi,
    partitioned_flow_mi,
    product_partition_mi,
    ridge_copula_mi,
    spline_flow_mi,
    student_t_mi,
)
from .estimators._partitions import _adaptive_partition_estimates
from .estimators._scalar import _design_folds, _score_designs
from .estimators.flexcode import _flexcode_score
from .estimators.ridge_copula import _ridge_score
from .estimators.screened import _screened_scores
from .estimators.spline_flow import _spline_score

CASES = ("independent", "dense-gaussian", "sparse-nonlinear", "scale-only")
SCALAR_METHODS = {
    "ridge-copula": ridge_copula_mi,
    "flexcode": flexcode_mi,
    "spline-flow": spline_flow_mi,
}
_FOLD_SCORES = {
    "ridge-copula": _ridge_score,
    "flexcode": _flexcode_score,
    "spline-flow": _spline_score,
}
METHODS = ("copula", "ksg", "screened", *SCALAR_METHODS)
FITTED_METHODS = {
    "gaussian": gaussian_mi,
    "student-t": student_t_mi,
    "gaussian-flow": gaussian_flow_mi,
    "histogram": histogram_mi,
    "product-partition": product_partition_mi,
    "partitioned-copula": partitioned_copula_mi,
    "partitioned-flow": partitioned_flow_mi,
    "gaussian-mixture": gaussian_mixture_mi,
    "joint-flow": joint_flow_mi,
    "mine": mine_mi,
}
MODEL_METHODS = (*METHODS, *FITTED_METHODS)
_PARTITION_MARGINALS = {
    "product-partition": None,
    "partitioned-copula": "copula",
    "partitioned-flow": "flow",
}
_NUMERICAL = {
    "gaussian-mixture": "monte-carlo",
    "joint-flow": "monte-carlo",
    "mine": "held-out-dv",
}
SEEDED_METHODS = (*_PARTITION_MARGINALS, *_NUMERICAL)
RHO = 0.7
SCALES = np.array([0.5, 2.0])


def _scale_channel_truth():
    """Average the KL of each normal component to the equal-weight mixture."""

    def integrand(value):
        log_components = -0.5 * (value / SCALES) ** 2 - np.log(
            np.sqrt(2 * np.pi) * SCALES
        )
        log_marginal = np.logaddexp(*log_components) - np.log(2)
        return float(np.sum(np.exp(log_components) * (log_components - log_marginal)))

    return quad(integrand, 0, np.inf, epsabs=1e-11)[0]


def scalar_sample(n, n_features, case, *, seed=41, replicate=0):
    """Generate X, scalar Y, and exact or quadrature reference MI in nats."""
    x, outcomes = _scalar_samples(n, n_features, (case,), seed, replicate)
    return x, *outcomes[case]


def _scalar_samples(n, n_features, cases, seed, replicate):
    x_rng = np.random.default_rng(np.random.SeedSequence([seed, replicate, 0]))
    x = x_rng.standard_normal((n, n_features))
    return x, {case: _outcome(x, case, seed, replicate) for case in cases}


def _outcome(x, case, seed, replicate):
    n, n_features = x.shape
    y_rng = np.random.default_rng(
        np.random.SeedSequence([seed, replicate, 1 + CASES.index(case)])
    )
    noise = y_rng.standard_normal(n)
    if case == "independent":
        return noise, 0.0
    if case == "scale-only":
        scale = np.where(x[:, -1] > 0, SCALES[1], SCALES[0])
        return scale * noise, _scale_channel_truth()
    if case == "dense-gaussian":
        signal = x.sum(axis=1) / np.sqrt(n_features)
    else:
        # The folded-normal CDF turns the magnitude into a uniform variable.
        signal = -ndtri(2 * ndtr(-np.abs(x[:, -1])))
    y = RHO * signal + np.sqrt(1 - RHO**2) * noise
    return y, float(-0.5 * np.log1p(-(RHO**2)))


def _ksg_backend(requested):
    if requested not in ("auto", "scipy", "shared"):
        raise ValueError("KSG backend must be auto, scipy, or shared.")
    if requested != "scipy":
        try:
            from .estimators.ksg._shared import shared_ksg_scores
        except ImportError as error:
            if requested == "shared":
                raise ValueError(
                    "The shared KSG benchmark requires the fast-benchmark extra."
                ) from error
        else:
            return shared_ksg_scores
    return None


def _validate_comparison(
    n, n_features, repeats, folds, threads, methods, *, datasets_only=False
):
    if (
        folds < 2
        or n < max(8, 2 * folds)
        or n_features < 1
        or repeats < 1
        or threads < 1
    ):
        raise ValueError(
            "Use at least two folds, eight pairs and two pairs per fold, with positive features, repeats, and threads."
        )
    if (
        not methods
        or len(set(methods)) != len(methods)
        or set(methods) - set(MODEL_METHODS)
    ):
        raise ValueError("Benchmark methods must be distinct supported methods.")
    if not datasets_only and n < 16 and set(methods) & {*_PARTITION_MARGINALS, "mine"}:
        raise ValueError(
            "Partition and MINE benchmarks require at least sixteen pairs."
        )


def _fitted_estimates(x, y, methods, seed):
    marginals = tuple(
        _PARTITION_MARGINALS[method]
        for method in methods
        if method in _PARTITION_MARGINALS
    )
    partitions = None
    for method in methods:
        if method in _PARTITION_MARGINALS:
            if partitions is None:
                partitions = _adaptive_partition_estimates(
                    x, y, regions=6, seed=seed, marginals=marginals
                )
            estimate = partitions[_PARTITION_MARGINALS[method]]
        else:
            options = {"seed": seed} if method in SEEDED_METHODS else {}
            estimate = FITTED_METHODS[method](x, y, **options)
        yield _NUMERICAL.get(method, "analytical"), estimate


def _baseline_estimates(x, outcomes, *, methods, shared_ksg, fold_seed, folds, threads):
    estimators = {
        "copula": gaussian_copula_mi,
        "ksg": partial(ksg_mi, workers=threads),
    }
    ksg_values = {}
    if shared_ksg is not None and "ksg" in methods:
        matrix = np.column_stack([y for y, _ in outcomes.values()])
        ksg_values = dict(zip(outcomes, shared_ksg(x, matrix, workers=threads)))
    screened = (
        _screened_scores(
            x,
            {case: y[:, None] for case, (y, _) in outcomes.items()},
            seed=fold_seed,
        )
        if "screened" in methods
        else {}
    )
    designs = ()
    if set(methods) & _FOLD_SCORES.keys():
        designs = tuple(_design_folds(x, folds=folds, seed=fold_seed))

    for case, (y, _) in outcomes.items():
        for method in methods:
            backend = ""
            if method == "ksg" and case in ksg_values:
                estimate = float(ksg_values[case])
                backend = "shared"
            elif method in _FOLD_SCORES:
                estimate = _score_designs(designs, y, _FOLD_SCORES[method])
            elif method == "screened":
                estimate = screened[case]
            else:
                estimate = estimators[method](x, y)
                if method == "ksg":
                    backend = "scipy"
            yield (case, method), (backend, estimate)


def _compare_scalar_outcomes(
    x, outcomes, *, methods, shared_ksg, fold_seed, folds, threads
):
    baseline_methods = tuple(method for method in methods if method in METHODS)
    fitted_methods = tuple(method for method in methods if method in FITTED_METHODS)
    with threadpool_limits(limits=threads, user_api="blas"):
        # Release the cached rank designs before allocating matrices for fitted models.
        baseline = dict(
            _baseline_estimates(
                x,
                outcomes,
                methods=baseline_methods,
                shared_ksg=shared_ksg,
                fold_seed=fold_seed,
                folds=folds,
                threads=threads,
            )
        )
        for case, (y, truth) in outcomes.items():
            fitted = _fitted_estimates(x, y, fitted_methods, fold_seed)
            for method in methods:
                if method in FITTED_METHODS:
                    backend, estimate = next(fitted)
                else:
                    backend, estimate = baseline[case, method]
                yield case, method, backend, truth, estimate


def run_scalar_benchmarks(
    n=20_000,
    n_features=1024,
    *,
    repeats=2,
    seed=41,
    folds=3,
    threads=4,
    methods=MODEL_METHODS,
    cases=CASES,
    ksg_backend="auto",
    datasets_only=False,
):
    """Yield one paired comparison row per estimator, scenario, and replicate."""
    methods, cases = tuple(methods), tuple(cases)
    _validate_comparison(
        n, n_features, repeats, folds, threads, methods, datasets_only=datasets_only
    )
    if not cases or len(set(cases)) != len(cases) or set(cases) - set(CASES):
        raise ValueError("Benchmark cases must be distinct supported cases.")

    shared_ksg = (
        _ksg_backend(ksg_backend) if "ksg" in methods and not datasets_only else None
    )
    for replicate in range(repeats):
        x, outcomes = _scalar_samples(n, n_features, cases, seed, replicate)
        if datasets_only:
            yield from dataset_rows(x, outcomes, replicate=replicate, seed=seed)
            continue
        for case, method, backend, truth, estimate in _compare_scalar_outcomes(
            x,
            outcomes,
            methods=methods,
            shared_ksg=shared_ksg,
            fold_seed=seed + replicate,
            folds=folds,
            threads=threads,
        ):
            yield {
                "case": case,
                "replicate": replicate,
                "seed": seed,
                "n_samples": n,
                "x_features": n_features,
                "y_features": 1,
                "method": method,
                "backend": backend,
                "true_mi_nats": truth,
                "mi_nats": estimate,
                "error_nats": estimate - truth,
            }
