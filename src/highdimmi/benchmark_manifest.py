"""Reproduce the dataset manifest for the published benchmark configurations."""

import csv

from .benchmarks import run_benchmarks
from .model_benchmarks import MODEL_CASES, run_model_benchmarks
from .noise_benchmarks import (
    CASES as NOISE_CASES,
    run_fixed_width_noise_benchmarks,
    run_noise_benchmarks,
)
from .scalar_benchmarks import CASES, run_scalar_benchmarks


def published_datasets():
    """Yield the dataset keys and SHA-256 digests for the published comparisons."""
    suites = (
        (
            "benchmark",
            run_benchmarks((64, 256), (1, 48), repeats=8, seed=0, datasets_only=True),
        ),
        (
            "benchmark-scalar",
            run_scalar_benchmarks(
                20_000, 1024, repeats=2, seed=41, cases=CASES, datasets_only=True
            ),
        ),
        (
            "benchmark-noise",
            run_noise_benchmarks(
                20_000,
                16,
                (16, 64, 256, 1024),
                repeats=2,
                seed=57,
                cases=NOISE_CASES,
                datasets_only=True,
            ),
        ),
        (
            "benchmark-noise-fixed",
            run_fixed_width_noise_benchmarks(
                20_000,
                1024,
                (1024, 512, 256, 64, 16, 1),
                repeats=2,
                seed=57,
                cases=NOISE_CASES,
                datasets_only=True,
            ),
        ),
        (
            "benchmark-models",
            run_model_benchmarks(
                20_000, 1024, repeats=2, seed=41, cases=MODEL_CASES, datasets_only=True
            ),
        ),
    )
    for suite, rows in suites:
        for row in rows:
            yield {"suite": suite, **row}


def verify_manifest(path, datasets, *, allow_subset=False):
    """Check all dataset keys and their digests, independently of CSV row order."""
    digest = "dataset_sha256"
    fields = (
        "suite",
        "kind",
        "case",
        "replicate",
        "seed",
        "n_samples",
        "x_features",
        "y_features",
        "informative_features",
    )

    def index(rows):
        indexed = {}
        for row in rows:
            key = tuple(str(row[field]) for field in fields)
            if key in indexed:
                raise ValueError(f"Duplicate dataset in manifest ({', '.join(key)}).")
            indexed[key] = row[digest]
        return indexed

    with open(path, newline="", encoding="utf-8-sig") as file:
        expected = index(csv.DictReader(file))
    actual = index(datasets)
    missing, extra = expected.keys() - actual.keys(), actual.keys() - expected.keys()
    if extra or (missing and not allow_subset):
        raise ValueError(
            f"Dataset manifest comparison found {len(extra)} generated keys absent from the reference "
            f"and {len(missing)} reference keys absent from the generated data."
        )
    for key, value in actual.items():
        if expected[key] != value:
            raise ValueError(f"Dataset SHA-256 mismatch ({', '.join(key)}).")
    return len(actual)
