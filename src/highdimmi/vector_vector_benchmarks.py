"""Known-MI vector-vector (d_y > 1) benchmark suite for wide representations."""

import math
from functools import partial

import numpy as np
from scipy.special import ndtr, ndtri
from threadpoolctl import threadpool_limits

from ._benchmark_data import dataset_rows
from .estimators import gaussian_copula_mi, ksg_mi
from .estimators.screened import _screened_scores
from .noise_benchmarks import _channel, _t_entropy
from .scalar_benchmarks import (
    FITTED_METHODS,
    _fitted_estimates,
    _validate_comparison,
)

VECTOR_BASELINE_METHODS = ("copula", "ksg", "screened")
VECTOR_METHODS = (*VECTOR_BASELINE_METHODS, *FITTED_METHODS)

VECTOR_CASES = (
    "independent",
    "low-rank-gaussian",
    "nonlinear-bijection",
    "multi-channel-nongaussian",
    "vector-parity-4",
    "concept-subspace-noisy",
    "shared-student-t",
    "high-mi-subspace",
)


def _bit_mi(flip):
    return float(math.log(2) + flip * math.log(flip) + (1 - flip) * math.log(1 - flip))


def _random_orthonormal(rng, rows, cols):
    q, r = np.linalg.qr(rng.standard_normal((rows, cols)))
    signs = np.where(np.diag(r) >= 0.0, 1.0, -1.0)
    return q * signs


def _gaussian_subspace_y(x, y_width, rank, rho, rng):
    """Embed `rank` canonical Gaussian pairs with correlation `rho` into Y."""
    n, x_width = x.shape
    u_x = _random_orthonormal(rng, x_width, rank)
    q_y = _random_orthonormal(rng, y_width, y_width)
    latent = x @ u_x
    noise = rng.standard_normal((n, y_width))
    w = noise.copy()
    w[:, :rank] = rho * latent + math.sqrt(1.0 - rho**2) * noise[:, :rank]
    y = w @ q_y.T
    truth = float(-0.5 * rank * math.log1p(-(rho**2)))
    return y, truth


def _nonlinear_bijection_sample(n, x_width, y_width, seed, replicate):
    """Rank-4 Gaussian latent pair wrapped by exact invertible nonlinear maps on X and Y."""
    rep_seed = seed + replicate
    x0 = np.random.default_rng([rep_seed, 11]).standard_normal((n, x_width))
    rng = np.random.default_rng([rep_seed, 12])
    rank = min(4, x_width, y_width)
    y0, truth = _gaussian_subspace_y(x0, y_width, rank, 0.7, rng)

    x = x0.copy()
    x_odd = x[:, 1::2].shape[1]
    if x_odd:
        x[:, 1::2] += 0.8 * np.tanh(x[:, ::2][:, :x_odd])
    x = np.sinh(0.35 * x)

    y = y0.copy()
    y_odd = y[:, 1::2].shape[1]
    if y_odd:
        y[:, 1::2] += 0.9 * np.sin(y[:, ::2][:, :y_odd])
    y = y + 0.15 * (y**3)
    return x, y, truth


def _concept_subspace_sample(n, x_width, y_width, seed, replicate):
    """Power-law correlated activations X paired with an 8-D mid-variance concept subspace Y."""
    rep_seed = seed + replicate
    z = np.random.default_rng([rep_seed, 21]).standard_normal((n, x_width))
    rng = np.random.default_rng([rep_seed, 22])
    q_x = _random_orthonormal(rng, x_width, x_width)
    sigma = np.arange(1, x_width + 1, dtype=np.float64) ** (-0.5)
    x = (z * sigma) @ q_x.T

    k = min(8, x_width, y_width)
    start = min(16, max(0, x_width - k))
    modes = z[:, start : start + k]
    per_mode_mi = 0.25
    rho = math.sqrt(-math.expm1(-2.0 * per_mode_mi))
    noise = rng.standard_normal((n, y_width))
    w = noise.copy()
    w[:, :k] = rho * modes + math.sqrt(1.0 - rho**2) * noise[:, :k]
    q_y = _random_orthonormal(rng, y_width, y_width)
    y = w @ q_y.T
    truth = float(k * per_mode_mi)
    return x, y, truth


def _shared_student_t_sample(n, x_width, y_width, seed, replicate):
    """Joint elliptical Student-t (df=3) with rank-4 scatter coupling and exact MI."""
    rep_seed = seed + replicate
    x0 = np.random.default_rng([rep_seed, 31]).standard_normal((n, x_width))
    rng = np.random.default_rng([rep_seed, 32])
    rank = min(4, x_width, y_width)
    rho, df = 0.6, 3
    y0, _ = _gaussian_subspace_y(x0, y_width, rank, rho, rng)
    scale = np.sqrt(df / rng.chisquare(df, n))
    truth = (
        _t_entropy(x_width, df)
        + _t_entropy(y_width, df)
        - _t_entropy(x_width + y_width, df, rank * math.log1p(-(rho**2)))
    )
    return x0 * scale[:, None], y0 * scale[:, None], float(truth)


def _shared_vector_outcomes(x, y_width, cases, seed, replicate):
    """Build exact-MI vector outcomes on a shared standard normal matrix X."""
    n, x_width = x.shape
    rep_seed = seed + replicate
    outcomes = {}

    for case in cases:
        if case == "independent":
            rng = np.random.default_rng([rep_seed, 100])
            outcomes[case] = rng.standard_normal((n, y_width)), 0.0

        elif case == "low-rank-gaussian":
            rng = np.random.default_rng([rep_seed, 101])
            rank = min(4, x_width, y_width)
            outcomes[case] = _gaussian_subspace_y(x, y_width, rank, 0.7, rng)

        elif case == "multi-channel-nongaussian":
            if x_width < 3 or y_width < 3:
                raise ValueError(
                    "multi-channel-nongaussian requires x_width >= 3 and y_width >= 3."
                )
            rng = np.random.default_rng([rep_seed, 102])
            u_x = _random_orthonormal(rng, x_width, 3)
            u = ndtr(x @ u_x)
            w_t, mi_t = _channel(u[:, 0], "student-t", rng)
            w_c, mi_c = _channel(u[:, 1], "clayton", rng)
            w_v, mi_v = _channel(u[:, 2], "wrapped-von-mises", rng)

            w = rng.standard_normal((n, y_width))
            w[:, 0] = w_t / math.sqrt(3.0)
            w[:, 1] = ndtri(np.clip(w_c, 1e-12, 1.0 - 1e-12))
            w[:, 2] = ndtri(np.clip(w_v, 1e-12, 1.0 - 1e-12))
            q_y = _random_orthonormal(rng, y_width, y_width)
            outcomes[case] = w @ q_y.T, float(mi_t + mi_c + mi_v)

        elif case == "vector-parity-4":
            if x_width < 8 or y_width < 4:
                raise ValueError("vector-parity-4 requires x_width >= 8 and y_width >= 4.")
            rng = np.random.default_rng([rep_seed, 103])
            chosen = rng.choice(x_width, 8, replace=False).reshape(4, 2)
            w = rng.standard_normal((n, y_width))
            flip = 0.05
            for idx in range(4):
                pair = x[:, chosen[idx]]
                bit = (pair[:, 0] * pair[:, 1] > 0).astype(int)
                sent = bit ^ (rng.random(n) < flip)
                unif = (sent + rng.random(n)) / 2.0
                w[:, idx] = ndtri(np.clip(unif, 1e-12, 1.0 - 1e-12))
            q_y = _random_orthonormal(rng, y_width, y_width)
            outcomes[case] = w @ q_y.T, float(4.0 * _bit_mi(flip))

        elif case == "high-mi-subspace":
            rng = np.random.default_rng([rep_seed, 104])
            rank = min(8, x_width, y_width)
            per_channel_mi = 0.5
            rho = math.sqrt(-math.expm1(-2.0 * per_channel_mi))
            outcomes[case] = _gaussian_subspace_y(x, y_width, rank, rho, rng)

        else:
            raise ValueError(f"Unknown vector-vector case: {case}")
    return outcomes


def _ksg_vector_backend(requested):
    if requested not in ("auto", "scipy", "shared"):
        raise ValueError("KSG backend must be auto, scipy, or shared.")
    if requested != "scipy":
        try:
            from .estimators.ksg._shared import shared_ksg_vector_scores
        except ImportError as error:
            if requested == "shared":
                raise ValueError(
                    "The shared KSG benchmark requires the fast-benchmark extra."
                ) from error
        else:
            return shared_ksg_vector_scores
    return None


def _vector_baseline_estimates(
    x, outcomes, *, methods, shared_ksg, fold_seed, threads
):
    estimators = {
        "copula": gaussian_copula_mi,
        "ksg": partial(ksg_mi, workers=threads),
    }
    ksg_values = {}
    if shared_ksg is not None and "ksg" in methods:
        ys = [y for y, _ in outcomes.values()]
        ksg_values = dict(zip(outcomes, shared_ksg(x, ys, workers=threads)))
    screened = (
        _screened_scores(
            x,
            {case: y for case, (y, _) in outcomes.items()},
            seed=fold_seed,
        )
        if "screened" in methods
        else {}
    )
    for case, (y, _) in outcomes.items():
        for method in methods:
            backend = ""
            if method == "ksg" and case in ksg_values:
                estimate = float(ksg_values[case])
                backend = "shared"
            elif method == "screened":
                estimate = screened[case]
            else:
                estimate = estimators[method](x, y)
                if method == "ksg":
                    backend = "scipy"
            yield (case, method), (backend, estimate)


def _compare_vector_outcomes(
    x, outcomes, *, methods, shared_ksg, fold_seed, threads
):
    baseline_methods = tuple(
        method for method in methods if method in VECTOR_BASELINE_METHODS
    )
    fitted_methods = tuple(method for method in methods if method in FITTED_METHODS)
    with threadpool_limits(limits=threads, user_api="blas"):
        baseline = dict(
            _vector_baseline_estimates(
                x,
                outcomes,
                methods=baseline_methods,
                shared_ksg=shared_ksg,
                fold_seed=fold_seed,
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


def vector_vector_datasets(n, x_width, y_width, repeats, seed, cases):
    """Yield the replicate, X, and labeled outcomes for each group sharing X."""
    separate = ("nonlinear-bijection", "concept-subspace-noisy", "shared-student-t")
    shared = tuple(case for case in cases if case not in separate)
    groups = ((shared,) if shared else ()) + tuple(
        (case,) for case in cases if case in separate
    )

    for replicate in range(repeats):
        for group in groups:
            if group == ("nonlinear-bijection",):
                x, y, truth = _nonlinear_bijection_sample(
                    n, x_width, y_width, seed, replicate
                )
                outcomes = {"nonlinear-bijection": (y, truth)}
            elif group == ("concept-subspace-noisy",):
                x, y, truth = _concept_subspace_sample(
                    n, x_width, y_width, seed, replicate
                )
                outcomes = {"concept-subspace-noisy": (y, truth)}
            elif group == ("shared-student-t",):
                x, y, truth = _shared_student_t_sample(
                    n, x_width, y_width, seed, replicate
                )
                outcomes = {"shared-student-t": (y, truth)}
            else:
                x = np.random.default_rng([seed + replicate, 99]).standard_normal(
                    (n, x_width)
                )
                outcomes = _shared_vector_outcomes(x, y_width, group, seed, replicate)
            yield replicate, x, outcomes


def run_vector_vector_benchmarks(
    n=20_000,
    x_width=1024,
    y_width=16,
    *,
    repeats=2,
    seed=73,
    folds=3,
    threads=4,
    methods=VECTOR_METHODS,
    cases=VECTOR_CASES,
    ksg_backend="auto",
    datasets_only=False,
):
    """Compare all vector-capable continuous estimators on exact-MI (X, Y) tasks (d_y > 1)."""
    methods, cases = tuple(methods), tuple(cases)
    if y_width < 2:
        raise ValueError("Vector-vector benchmarks require y_width >= 2.")
    _validate_comparison(
        n, x_width, repeats, folds, threads, methods, datasets_only=datasets_only
    )
    unsupported = set(methods) - set(VECTOR_METHODS)
    if unsupported:
        raise ValueError(
            f"Methods not supported for vector-vector (d_y > 1): {sorted(unsupported)}"
        )
    if not cases or len(set(cases)) != len(cases) or set(cases) - set(VECTOR_CASES):
        raise ValueError(
            "Benchmark cases must be distinct supported vector-vector cases."
        )

    ksg = (
        _ksg_vector_backend(ksg_backend)
        if "ksg" in methods and not datasets_only
        else None
    )
    baseline = tuple(method for method in methods if method in VECTOR_BASELINE_METHODS)
    fitted = tuple(method for method in methods if method in FITTED_METHODS)
    passes = tuple(selected for selected in (baseline, fitted) if selected)

    for replicate, x, outcomes in vector_vector_datasets(n, x_width, y_width, repeats, seed, cases):
        if datasets_only:
            yield from dataset_rows(x, outcomes, replicate=replicate, seed=seed)
            continue

        for selected in passes:
            for case, method, backend, truth, estimate in _compare_vector_outcomes(
                x,
                outcomes,
                methods=selected,
                shared_ksg=ksg if "ksg" in selected else None,
                fold_seed=seed + replicate,
                threads=threads,
            ):
                yield {
                    "case": case,
                    "replicate": replicate,
                    "seed": seed,
                    "n_samples": n,
                    "x_features": x_width,
                    "y_features": y_width,
                    "method": method,
                    "backend": backend,
                    "true_mi_nats": truth,
                    "mi_nats": estimate,
                    "error_nats": estimate - truth,
                }
