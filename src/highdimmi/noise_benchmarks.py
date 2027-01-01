"""Non-Gaussian vector–scalar comparisons with independent noise features."""

import numpy as np
from scipy.special import digamma, gammaln, i0, i1, ndtr, stdtrit

from ._benchmark_data import dataset_rows

from .scalar_benchmarks import (
    MODEL_METHODS,
    _compare_scalar_outcomes,
    _ksg_backend,
    _validate_comparison,
)

CASES = ("independent", "student-t", "clayton", "wrapped-von-mises")
WIDTHS = (16, 64, 256, 1024)
FIXED_WIDTH = 1024
ACTIVE_COUNTS = (1024, 512, 256, 64, 16, 1)
T_DF = 3
T_RHO = 0.6
CLAYTON_THETA = 2.0
PHASE_KAPPA = 2.0


def _t_entropy(dimension, df, log_det=0):
    half_df = df / 2
    half_sum = (df + dimension) / 2
    return (
        gammaln(half_df)
        - gammaln(half_sum)
        + (dimension * np.log(df * np.pi) + log_det) / 2
        + half_sum * (digamma(half_sum) - digamma(half_df))
    )


def _channel(u, case, rng):
    if case == "independent":
        return rng.random(len(u)), 0.0
    if case == "student-t":
        latent = stdtrit(T_DF, u)
        conditional_scale = np.sqrt((T_DF + latent**2) * (1 - T_RHO**2) / (T_DF + 1))
        y = T_RHO * latent + conditional_scale * rng.standard_t(T_DF + 1, len(u))
        truth = 2 * _t_entropy(1, T_DF) - _t_entropy(2, T_DF, np.log1p(-(T_RHO**2)))
        return y, float(truth)
    if case == "clayton":
        theta = CLAYTON_THETA
        w = np.maximum(rng.random(len(u)), np.finfo(float).tiny)
        y = (1 + u ** (-theta) * np.expm1(-theta / (1 + theta) * np.log(w))) ** (
            -1 / theta
        )
        return y, float(np.log1p(theta) - theta / (1 + theta))
    angle = rng.vonmises(0, PHASE_KAPPA, len(u))
    y = (u + angle / (2 * np.pi)) % 1
    truth = PHASE_KAPPA * i1(PHASE_KAPPA) / i0(PHASE_KAPPA) - np.log(i0(PHASE_KAPPA))
    return y, float(truth)


def _matched_samples(n, active, width, cases, seed, replicate):
    def rng(stream):
        return np.random.default_rng(np.random.SeedSequence([seed, replicate, stream]))

    latent = rng(0).standard_normal((n, active))
    u = ndtr(latent.sum(axis=1) / np.sqrt(active))
    # Feature-wise draws make prefixes repeatable when the largest width changes.
    noise = rng(1).random((width - active, n)).T
    columns = np.column_stack((ndtr(latent), noise))
    priorities = rng(2).random(width)
    outcomes = {case: _channel(u, case, rng(3 + CASES.index(case))) for case in cases}
    return columns, priorities, outcomes


def _fixed_width_samples(n, width, active_counts, cases, seed, replicate):
    def rng(stream):
        return np.random.default_rng(np.random.SeedSequence([seed, replicate, stream]))

    latent = rng(0).standard_normal((n, width))
    support = rng(1).permutation(width)
    signal_cases = tuple(case for case in cases if case != "independent")
    outcomes = {}
    if signal_cases:
        for active in active_counts:
            u = ndtr(latent[:, support[:active]].sum(axis=1) / np.sqrt(active))
            # Reuse the same channel innovations across informative-feature counts.
            for case in signal_cases:
                outcomes[case, active] = _channel(u, case, rng(2 + CASES.index(case)))
    if "independent" in cases:
        outcomes["independent", 0] = rng(2).random(n), 0.0
    return ndtr(latent), outcomes


def _validate_cases(cases):
    if not cases or len(set(cases)) != len(cases) or set(cases) - set(CASES):
        raise ValueError("Benchmark cases must be distinct supported cases.")


def _noise_rows(x, outcomes, *, replicate, seed, methods, shared_ksg, folds, threads):
    n, width = x.shape
    for (
        (case, informative),
        method,
        backend,
        truth,
        estimate,
    ) in _compare_scalar_outcomes(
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
            "x_features": width,
            "y_features": 1,
            "informative_features": informative,
            "noise_features": width - informative,
            "noise_fraction": (width - informative) / width,
            "method": method,
            "backend": backend,
            "true_mi_nats": truth,
            "mi_nats": estimate,
            "error_nats": estimate - truth,
        }


def noise_datasets(n, active, widths, repeats, seed, cases):
    """Yield the replicate, X, and labeled outcomes for each total width."""
    for replicate in range(repeats):
        columns, priorities, outcomes = _matched_samples(
            n, active, max(widths), cases, seed, replicate
        )
        labeled_outcomes = {
            (case, 0 if case == "independent" else active): outcome
            for case, outcome in outcomes.items()
        }
        for width in widths:
            order = np.argsort(priorities[:width], kind="stable")
            x = columns[:, order]
            yield replicate, x, labeled_outcomes


def run_noise_benchmarks(
    n=20_000,
    active=16,
    widths=WIDTHS,
    *,
    repeats=2,
    seed=57,
    folds=3,
    threads=4,
    methods=MODEL_METHODS,
    cases=CASES,
    ksg_backend="auto",
    datasets_only=False,
):
    """Yield matched comparisons as independent columns are appended to X."""
    widths, methods, cases = tuple(widths), tuple(methods), tuple(cases)
    _validate_comparison(
        n, active, repeats, folds, threads, methods, datasets_only=datasets_only
    )
    if not widths or min(widths) < active or len(set(widths)) != len(widths):
        raise ValueError(
            "Use distinct total widths at least as large as the active block."
        )
    _validate_cases(cases)

    shared_ksg = (
        _ksg_backend(ksg_backend) if "ksg" in methods and not datasets_only else None
    )
    for replicate, x, outcomes in noise_datasets(n, active, widths, repeats, seed, cases):
        if datasets_only:
            yield from dataset_rows(
                x, outcomes, replicate=replicate, seed=seed
            )
            continue
        yield from _noise_rows(
            x,
            outcomes,
            replicate=replicate,
            seed=seed,
            methods=methods,
            shared_ksg=shared_ksg,
            folds=folds,
            threads=threads,
        )


def fixed_width_datasets(n, width, active_counts, repeats, seed, cases):
    """Yield the replicate, X, and labeled outcomes at a fixed total width."""
    for replicate in range(repeats):
        yield (
            replicate,
            *_fixed_width_samples(n, width, active_counts, cases, seed, replicate),
        )


def run_fixed_width_noise_benchmarks(
    n=20_000,
    width=FIXED_WIDTH,
    active_counts=ACTIVE_COUNTS,
    *,
    repeats=2,
    seed=57,
    folds=3,
    threads=4,
    methods=MODEL_METHODS,
    cases=CASES,
    ksg_backend="auto",
    datasets_only=False,
):
    """Yield comparisons as the number of informative columns changes at fixed width."""
    active_counts, methods, cases = tuple(active_counts), tuple(methods), tuple(cases)
    _validate_comparison(
        n, width, repeats, folds, threads, methods, datasets_only=datasets_only
    )
    _validate_cases(cases)
    if (
        not active_counts
        or min(active_counts) < 1
        or max(active_counts) > width
        or len(set(active_counts)) != len(active_counts)
    ):
        raise ValueError(
            "Use distinct informative counts between 1 and the total width."
        )

    shared_ksg = (
        _ksg_backend(ksg_backend) if "ksg" in methods and not datasets_only else None
    )
    for replicate, x, outcomes in fixed_width_datasets(
        n, width, active_counts, repeats, seed, cases
    ):
        if datasets_only:
            yield from dataset_rows(x, outcomes, replicate=replicate, seed=seed)
            continue
        yield from _noise_rows(
            x,
            outcomes,
            replicate=replicate,
            seed=seed,
            methods=methods,
            shared_ksg=shared_ksg,
            folds=folds,
            threads=threads,
        )
