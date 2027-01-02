"""Generate and verify the dataset manifest for the published benchmarks."""

import csv
from collections import Counter

from ._benchmark_data import dataset_rows, sketch_distance
from .benchmarks import run_benchmarks
from . import low_dimensional_benchmarks as low
from .model_benchmarks import MODEL_CASES, model_datasets
from .multi_index_benchmarks import MULTI_INDEX_CASES, multi_index_datasets
from .noise_benchmarks import (
    ACTIVE_COUNTS,
    CASES as NOISE_CASES,
    FIXED_WIDTH,
    WIDTHS,
    fixed_width_datasets,
    noise_datasets,
)
from .scalar_benchmarks import CASES, run_scalar_benchmarks
from .vector_vector_benchmarks import VECTOR_CASES, vector_vector_datasets

# Rounding in NumPy, SciPy, and BLAS moves the sketches by at most 2e-9 of the RMS
# between the environments listed in benchmarks/reproducibility.md.
SKETCH_TOLERANCE = 1e-7

# Arrays of the ranked suites and the vector track: manifest suite, seed, generator.
RESULT_SUITES = {
    "fitted-models": (
        "benchmark-models",
        41,
        lambda seed: model_datasets(20_000, 1024, 2, seed, MODEL_CASES),
    ),
    "multi-index": (
        "benchmark-multi-index",
        41,
        lambda seed: multi_index_datasets(20_000, 1024, 2, seed, MULTI_INDEX_CASES),
    ),
    "additive-noise": (
        "benchmark-noise",
        57,
        lambda seed: noise_datasets(20_000, 16, WIDTHS, 2, seed, NOISE_CASES),
    ),
    "fixed-width": (
        "benchmark-noise-fixed",
        57,
        lambda seed: fixed_width_datasets(
            20_000, FIXED_WIDTH, ACTIVE_COUNTS, 2, seed, NOISE_CASES
        ),
    ),
    "vector-vector": (
        "benchmark-vector-vector",
        73,
        lambda seed: vector_vector_datasets(20_000, 1024, 16, 2, seed, VECTOR_CASES),
    ),
    **{
        suite: (f"benchmark-{suite}", low.SEED, lambda seed, p=pattern: low.datasets(p, seed))
        for suite, pattern in zip(low.SUITES, low.PATTERNS)
    },
}
MANIFEST_SUITES = (
    "benchmark",
    "benchmark-scalar",
    *(suite for suite, _, _ in RESULT_SUITES.values()),
)


def published_datasets(suites=MANIFEST_SUITES):
    """Yield the dataset keys and fingerprints for the published comparisons."""
    for suite in suites:
        if suite == "benchmark":
            rows = run_benchmarks(
                (64, 256), (1, 48), repeats=8, seed=0, datasets_only=True
            )
        elif suite == "benchmark-scalar":
            rows = run_scalar_benchmarks(
                20_000, 1024, repeats=2, seed=41, cases=CASES, datasets_only=True
            )
        else:
            seed, generate = next(
                (seed, generate)
                for name, seed, generate in RESULT_SUITES.values()
                if name == suite
            )
            rows = (
                row
                for replicate, x, outcomes in generate(seed)
                for row in dataset_rows(x, outcomes, replicate=replicate, seed=seed)
            )
        for row in rows:
            yield {"suite": suite, **row}


def verify_manifest(path, datasets, *, allow_subset=False):
    """Check all dataset keys and fingerprints, independently of CSV row order.

    A dataset passes if its SHA-256 digest matches, or if its numerical sketch agrees
    within SKETCH_TOLERANCE. Return how many passed in each way, as a Counter with
    the keys "exact" and "numerical".
    """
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
            indexed[key] = row["dataset_sha256"], row.get("dataset_sketch") or ""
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
    matches = Counter(exact=0, numerical=0)
    for key, (digest, sketch) in actual.items():
        recorded_digest, recorded_sketch = expected[key]
        if recorded_digest == digest:
            matches["exact"] += 1
            continue
        distance = sketch_distance(recorded_sketch, sketch)
        if not distance <= SKETCH_TOLERANCE:
            raise ValueError(
                f"Dataset SHA-256 mismatch ({', '.join(key)}), and the values differ "
                f"by more than rounding (sketch distance {distance:.1e})."
            )
        matches["numerical"] += 1
    return matches


def describe_matches(matches):
    """Summarize verify_manifest's result in one sentence."""
    return (
        f"Verified {matches.total()} datasets: {matches['exact']} by SHA-256 and "
        f"{matches['numerical']} numerically, within rounding."
    )
