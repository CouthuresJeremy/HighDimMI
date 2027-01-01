"""Run estimates and benchmarks from the command line."""

import argparse
import csv
import json
import sys

import numpy as np

from ._version import __version__
from .benchmark_manifest import (
    MANIFEST_SUITES,
    describe_matches,
    published_datasets,
    verify_manifest,
)
from .benchmark_reporting import reproduce_figures, summarize_replicates
from .benchmarks import run_benchmarks
from .estimators import (
    discrete_mi,
    gaussian_copula_mi,
    ksg_mi,
    screened_copula_mi,
    shannon_mi,
)
from .model_benchmarks import MODEL_CASES, run_model_benchmarks
from .multi_index_benchmarks import MULTI_INDEX_CASES, run_multi_index_benchmarks
from .vector_vector_benchmarks import (
    VECTOR_CASES,
    VECTOR_METHODS,
    run_vector_vector_benchmarks,
)
from .noise_benchmarks import (
    ACTIVE_COUNTS,
    CASES as NOISE_CASES,
    FIXED_WIDTH,
    WIDTHS,
    run_fixed_width_noise_benchmarks,
    run_noise_benchmarks,
)
from .scalar_benchmarks import (
    CASES,
    FITTED_METHODS,
    MODEL_METHODS,
    SCALAR_METHODS,
    SEEDED_METHODS,
    run_scalar_benchmarks,
)


def _estimate(args):
    if args.kind == "continuous-ordinal":
        method = args.method or "copula"
        if method not in MODEL_METHODS:
            raise ValueError(
                "Choose a continuous estimator for continuous ordinal inputs."
            )
    else:
        method = args.method or "plugin"
        if method not in ("plugin", "shannon"):
            raise ValueError("Choose plugin or shannon for discrete inputs.")

    if method != "ksg" and args.k is not None:
        raise ValueError("--k applies only to KSG.")
    if (
        method not in ("screened", *SCALAR_METHODS, *SEEDED_METHODS)
        and args.seed is not None
    ):
        raise ValueError(
            "--seed applies only to estimators that use random draws or folds."
        )

    archive = np.load(args.data, allow_pickle=False)
    if not isinstance(archive, np.lib.npyio.NpzFile):
        raise ValueError("Provide an NPZ archive with arrays named x and y.")
    with archive as data:
        x, y = data["x"], data["y"]
    if args.kind == "discrete-ordinal" and any(
        rows.dtype.kind not in "iuf" for rows in (x, y)
    ):
        raise ValueError("Use numeric level codes for discrete ordinal inputs.")

    if method == "copula":
        estimate = gaussian_copula_mi(x, y)
    elif method == "ksg":
        estimate = ksg_mi(x, y, k=3 if args.k is None else args.k)
    elif method == "screened":
        estimate = screened_copula_mi(x, y, seed=0 if args.seed is None else args.seed)
    elif method in SCALAR_METHODS:
        estimate = SCALAR_METHODS[method](
            x, y, seed=0 if args.seed is None else args.seed
        )
    elif method in FITTED_METHODS:
        options = (
            {"seed": 0 if args.seed is None else args.seed}
            if method in SEEDED_METHODS
            else {}
        )
        estimate = FITTED_METHODS[method](x, y, **options)
    elif method == "shannon":
        estimate = shannon_mi(x, y)
    else:
        estimate = discrete_mi(x, y)

    print(json.dumps({"kind": args.kind, "method": method, "mi_nats": estimate}))


def _write_rows(results):
    rows = iter(results)
    first = next(rows)
    writer = csv.DictWriter(sys.stdout, fieldnames=first.keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerow(first)
    writer.writerows(rows)


def _write_benchmark(args, benchmark, *values, **options):
    def rows(datasets_only):
        return benchmark(*values, **options, datasets_only=datasets_only)

    def datasets():
        return ({"suite": args.command, **row} for row in rows(True))

    if args.datasets_only:
        _write_rows(datasets())
        return
    if args.verify_datasets:
        matches = verify_manifest(args.verify_datasets, datasets(), allow_subset=True)
        print(describe_matches(matches), file=sys.stderr)
    _write_rows(rows(False))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--version", action="version", version=f"HighDimMI {__version__}"
    )
    commands = parser.add_subparsers(dest="command", required=True)

    summary = commands.add_parser(
        "benchmark-summary",
        help="Derive mean MI, bias, and RMSE from raw replicate estimates.",
    )
    summary.add_argument("csv")
    summary.add_argument(
        "--relative-error",
        action="store_true",
        help="Include signed relative error in percent for positive references.",
    )
    figures = commands.add_parser(
        "benchmark-figures",
        help="Render the two published benchmark figures from result CSVs.",
    )
    figures.add_argument("--input-dir", default="benchmarks")
    figures.add_argument("--output-dir", default="build/figures")
    figures.add_argument(
        "--noise-comparison",
        action="store_true",
        help="Also render the full 16-method noise-sweep comparison.",
    )
    manifest = commands.add_parser(
        "benchmark-manifest",
        help="Generate or verify the published dataset fingerprints.",
    )
    manifest.add_argument(
        "--verify", metavar="CSV", help="Compare against a saved manifest."
    )
    manifest.add_argument(
        "--suites",
        nargs="+",
        choices=MANIFEST_SUITES,
        default=MANIFEST_SUITES,
        help="Restrict to some suites (default: all).",
    )

    estimate = commands.add_parser(
        "estimate", help="Estimate MI from an NPZ file with x and y arrays."
    )
    estimate.add_argument(
        "data", help="NPZ file containing paired arrays named x and y"
    )
    estimate.add_argument(
        "--kind",
        choices=("continuous-ordinal", "discrete-ordinal", "discrete-categorical"),
        default="continuous-ordinal",
    )
    estimate.add_argument("--method", choices=(*MODEL_METHODS, "plugin", "shannon"))
    estimate.add_argument("--k", type=int, help="Neighbor count for KSG (default: 3)")
    estimate.add_argument(
        "--seed", type=int, help="Fold seed for cross-fitted methods (default: 0)"
    )

    benchmark = commands.add_parser("benchmark", help="Write benchmark results as CSV.")
    benchmark.add_argument("--samples", type=int, nargs="+", default=[64, 256])
    benchmark.add_argument("--dimensions", type=int, nargs="+", default=[1, 48])
    benchmark.add_argument("--repeats", type=int, default=8)
    benchmark.add_argument("--seed", type=int, default=0)

    scalar = commands.add_parser(
        "benchmark-scalar",
        help="Benchmark a wide feature block paired with one scalar.",
    )
    noise = commands.add_parser(
        "benchmark-noise",
        help="Compare MI estimates as independent input features are added.",
    )
    fixed_width = commands.add_parser(
        "benchmark-noise-fixed",
        help="Vary the number of uninformative input features at fixed total width.",
    )
    models = commands.add_parser(
        "benchmark-models",
        help="Compare analytical fitted models, numerical estimates, and existing baselines.",
    )
    multi_index = commands.add_parser(
        "benchmark-multi-index",
        help="Compare all estimators on multi-index exact-MI challenges plus a null control.",
    )
    vector_vector = commands.add_parser(
        "benchmark-vector-vector",
        help="Compare vector-capable estimators on exact-MI vector-vector (d_y > 1) challenges.",
    )
    for comparison, seed in (
        (scalar, 41),
        (noise, 57),
        (fixed_width, 57),
        (models, 41),
        (multi_index, 41),
    ):
        comparison.add_argument("--samples", type=int, default=20_000)
        comparison.add_argument("--repeats", type=int, default=2)
        comparison.add_argument("--folds", type=int, default=3)
        comparison.add_argument("--seed", type=int, default=seed)
        comparison.add_argument("--threads", type=int, default=4)
        comparison.add_argument(
            "--methods", nargs="+", choices=MODEL_METHODS, default=MODEL_METHODS
        )
        comparison.add_argument(
            "--ksg-backend", choices=("auto", "scipy", "shared"), default="auto"
        )
    vector_vector.add_argument("--samples", type=int, default=20_000)
    vector_vector.add_argument("--x-features", type=int, default=1024)
    vector_vector.add_argument("--y-features", type=int, default=16)
    vector_vector.add_argument("--repeats", type=int, default=2)
    vector_vector.add_argument("--folds", type=int, default=3)
    vector_vector.add_argument("--seed", type=int, default=73)
    vector_vector.add_argument("--threads", type=int, default=4)
    vector_vector.add_argument(
        "--methods", nargs="+", choices=VECTOR_METHODS, default=VECTOR_METHODS
    )
    vector_vector.add_argument(
        "--cases", nargs="+", choices=VECTOR_CASES, default=VECTOR_CASES
    )
    vector_vector.add_argument(
        "--ksg-backend", choices=("auto", "scipy", "shared"), default="auto"
    )
    scalar.add_argument("--features", type=int, default=1024)
    scalar.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    noise.add_argument("--active-features", type=int, default=16)
    noise.add_argument("--widths", type=int, nargs="+", default=WIDTHS)
    noise.add_argument("--cases", nargs="+", choices=NOISE_CASES, default=NOISE_CASES)
    fixed_width.add_argument("--features", type=int, default=FIXED_WIDTH)
    fixed_width.add_argument(
        "--active-counts",
        type=int,
        nargs="+",
        default=ACTIVE_COUNTS,
        help="Informative column counts for the dependent channels.",
    )
    fixed_width.add_argument(
        "--cases", nargs="+", choices=NOISE_CASES, default=NOISE_CASES
    )
    models.add_argument("--features", type=int, default=1024)
    models.add_argument("--cases", nargs="+", choices=MODEL_CASES, default=MODEL_CASES)
    multi_index.add_argument("--features", type=int, default=1024)
    multi_index.add_argument(
        "--cases", nargs="+", choices=MULTI_INDEX_CASES, default=MULTI_INDEX_CASES
    )
    for comparison in (
        benchmark,
        scalar,
        noise,
        fixed_width,
        models,
        multi_index,
        vector_vector,
    ):
        fingerprints = comparison.add_mutually_exclusive_group()
        fingerprints.add_argument(
            "--datasets-only",
            action="store_true",
            help="Write dataset fingerprints without fitting estimators.",
        )
        fingerprints.add_argument(
            "--verify-datasets",
            metavar="CSV",
            help="Verify generated dataset fingerprints before fitting.",
        )

    args = parser.parse_args(argv)
    try:
        if args.command == "estimate":
            _estimate(args)
        elif args.command == "benchmark-summary":
            _write_rows(
                summarize_replicates(args.csv, relative_error=args.relative_error)
            )
        elif args.command == "benchmark-figures":
            for path in reproduce_figures(
                args.input_dir, args.output_dir, noise_comparison=args.noise_comparison
            ):
                print(path)
        elif args.command == "benchmark-manifest":
            if args.verify:
                partial = set(args.suites) != set(MANIFEST_SUITES)
                matches = verify_manifest(
                    args.verify, published_datasets(args.suites), allow_subset=partial
                )
                print(describe_matches(matches))
            else:
                _write_rows(published_datasets(args.suites))
        elif args.command in ("benchmark-scalar", "benchmark-models", "benchmark-multi-index"):
            if args.command == "benchmark-models":
                benchmark_function = run_model_benchmarks
            elif args.command == "benchmark-multi-index":
                benchmark_function = run_multi_index_benchmarks
            else:
                benchmark_function = run_scalar_benchmarks
            _write_benchmark(
                args,
                benchmark_function,
                args.samples,
                args.features,
                repeats=args.repeats,
                seed=args.seed,
                folds=args.folds,
                threads=args.threads,
                methods=args.methods,
                cases=args.cases,
                ksg_backend=args.ksg_backend,
            )
        elif args.command == "benchmark-vector-vector":
            _write_benchmark(
                args,
                run_vector_vector_benchmarks,
                args.samples,
                args.x_features,
                args.y_features,
                repeats=args.repeats,
                seed=args.seed,
                folds=args.folds,
                threads=args.threads,
                methods=args.methods,
                cases=args.cases,
                ksg_backend=args.ksg_backend,
            )
        elif args.command == "benchmark-noise":
            _write_benchmark(
                args,
                run_noise_benchmarks,
                args.samples,
                args.active_features,
                args.widths,
                repeats=args.repeats,
                seed=args.seed,
                folds=args.folds,
                threads=args.threads,
                methods=args.methods,
                cases=args.cases,
                ksg_backend=args.ksg_backend,
            )
        elif args.command == "benchmark-noise-fixed":
            _write_benchmark(
                args,
                run_fixed_width_noise_benchmarks,
                args.samples,
                args.features,
                args.active_counts,
                repeats=args.repeats,
                seed=args.seed,
                folds=args.folds,
                threads=args.threads,
                methods=args.methods,
                cases=args.cases,
                ksg_backend=args.ksg_backend,
            )
        else:
            _write_benchmark(
                args,
                run_benchmarks,
                args.samples,
                args.dimensions,
                repeats=args.repeats,
                seed=args.seed,
            )
    except (ValueError, KeyError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
