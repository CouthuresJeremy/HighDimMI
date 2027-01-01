#!/usr/bin/env python3
"""Run a submitted estimator on the official datasets and write its results.csv.

Usage:
    python scripts/run_submission.py submissions/estimators/<slug>
    python scripts/run_submission.py submissions/estimators/<slug> --suites fitted-models
    python scripts/run_submission.py submissions/estimators/<slug> --check

Each dataset is checked against benchmarks/dataset-manifest.csv before it is used.
The estimator receives only x, y, and a seed (the dataset seed plus the replicate).
--check reruns the estimator and compares it with the saved results.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Iterator

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from highdimmi._benchmark_data import dataset_rows  # noqa: E402
from highdimmi.benchmark_manifest import RESULT_SUITES, verify_manifest  # noqa: E402
from verify_submission import load_module  # noqa: E402

MANIFEST = ROOT / "benchmarks" / "dataset-manifest.csv"
RANKED_SUITES = ("fitted-models", "multi-index", "additive-noise", "fixed-width")
KEY = ("suite", "case", "replicate", "seed", "x_features", "informative_features")


def suite_results(suite: str, method: str, estimate_mi: Any) -> Iterator[dict[str, Any]]:
    manifest_suite, seed, generate = RESULT_SUITES[suite]
    for replicate, x, outcomes in generate(seed):
        datasets = [
            {"suite": manifest_suite, **row}
            for row in dataset_rows(x, outcomes, replicate=replicate, seed=seed)
        ]
        verify_manifest(MANIFEST, datasets, allow_subset=True)
        for row, (y, truth) in zip(datasets, outcomes.values()):
            start = time.perf_counter()
            # Copies keep an estimator that edits its inputs from changing later runs.
            estimate = float(
                estimate_mi(x.copy(), y.reshape(len(y), -1).copy(), seed=seed + replicate)
            )
            if not math.isfinite(estimate):
                raise ValueError(f"{suite}/{row['case']}: estimate is not finite: {estimate}")
            width, informative = row["x_features"], row["informative_features"]
            noise = "" if informative == "" else width - informative
            yield {
                "suite": suite,
                "case": row["case"],
                "replicate": replicate,
                "seed": seed,
                "n_samples": row["n_samples"],
                "x_features": width,
                "y_features": row["y_features"],
                "informative_features": informative,
                "noise_features": noise,
                "noise_fraction": "" if noise == "" else noise / width,
                "method": method,
                "backend": "",
                "true_mi_nats": truth,
                "mi_nats": estimate,
                "error_nats": estimate - truth,
                "wall_time_s": round(time.perf_counter() - start, 3),
            }


def _key(row: dict[str, Any]) -> tuple[str, ...]:
    return tuple(str(row[field]) for field in KEY)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("path", type=Path, help="Path to an estimator submission directory.")
    parser.add_argument(
        "--suites",
        nargs="+",
        choices=tuple(RESULT_SUITES),
        help="Suites to run. Default: the four ranked suites, plus vector-vector if "
        "supported_shapes in metadata.json includes it. Other saved suites are kept.",
    )
    parser.add_argument(
        "--check", action="store_true", help="Compare a rerun with results.csv."
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=1e-6,
        help="Largest accepted difference in nats for --check (default: 1e-6).",
    )
    args = parser.parse_args()

    meta = json.loads((args.path / "metadata.json").read_text(encoding="utf-8"))
    module = load_module(args.path / "estimator.py", f"submission_{meta['id']}")
    suites = args.suites or [
        *RANKED_SUITES,
        *(["vector-vector"] if "vector-vector" in meta["supported_shapes"].lower() else []),
    ]
    results_path = args.path / "results.csv"
    if args.check and not results_path.exists():
        raise FileNotFoundError(f"Missing {results_path}")

    rows = []
    for suite in suites:
        for row in suite_results(suite, meta["id"], module.estimate_mi):
            rows.append(row)
            print(
                f"{suite:15s} {row['case']:24s} d={row['x_features']:<5d} "
                f"k={str(row['informative_features']):5s} rep={row['replicate']} "
                f"true={row['true_mi_nats']:.4f} estimate={row['mi_nats']:+.4f} "
                f"({row['wall_time_s']:.1f} s)",
                flush=True,
            )

    # Read late, so that a run of other suites that finished meanwhile is kept.
    saved = []
    if results_path.exists():
        with results_path.open(encoding="utf-8", newline="") as file:
            saved = list(csv.DictReader(file))
    if args.check:
        recorded = {_key(row): float(row["mi_nats"]) for row in saved}
        differing = [
            row
            for row in rows
            if not abs(recorded.get(_key(row), math.inf) - row["mi_nats"]) <= args.tolerance
        ]
        for row in differing:
            print(
                f"[DIFF] {'/'.join(_key(row))}: saved {recorded.get(_key(row), 'nothing')}, "
                f"rerun {row['mi_nats']}"
            )
        print(f"{len(rows) - len(differing)}/{len(rows)} results reproduced.")
        return 1 if differing else 0

    rows = [row for row in saved if row["suite"] not in suites] + rows
    with results_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"[OK] Wrote {len(rows)} results to {results_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
