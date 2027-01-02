#!/usr/bin/env python3
"""Run a submitted estimator on the official datasets and write its results.csv.

Usage:
    python scripts/run_submission.py submissions/estimators/<slug>
    python scripts/run_submission.py submissions/estimators/<slug> --suites fitted-models
    python scripts/run_submission.py submissions/estimators/<slug> --check
    python scripts/run_submission.py submissions/estimators/<slug> --fresh-seed

Each dataset is checked against benchmarks/dataset-manifest.csv before it is used.
The estimator receives only x, y, and a seed (the dataset seed plus the replicate).
--check reruns the estimator and compares it with the saved results. --fresh-seed
runs it on new draws from the same distributions, which nobody can have tuned it to,
and compares the errors with the saved results. It does not change results.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import secrets
import sys
import time
from pathlib import Path
from typing import Any, Iterator

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from highdimmi._benchmark_data import dataset_rows  # noqa: E402
from highdimmi.benchmark_manifest import RESULT_SUITES, verify_manifest  # noqa: E402
from verify_submission import load_module  # noqa: E402
from rankings import RANKED_SUITES, RANKINGS, SUITE_ORDER, selected_suites  # noqa: E402

MANIFEST = ROOT / "benchmarks" / "dataset-manifest.csv"
KEY = ("suite", "case", "replicate", "seed", "x_features", "y_features", "informative_features")
REPLICATES = 2


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write result rows to a CSV file, creating parent directories if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def find_differences(
    saved: list[dict[str, Any]], rerun: list[dict[str, Any]], tolerance: float
) -> list[tuple[dict[str, Any], float | None]]:
    """Return rerun rows whose estimate differs from saved results beyond tolerance."""
    recorded = {_key(row): float(row["mi_nats"]) for row in saved}
    differing: list[tuple[dict[str, Any], float | None]] = []
    for row in rerun:
        prev = recorded.get(_key(row))
        if prev is None or not abs(prev - float(row["mi_nats"])) <= tolerance:
            differing.append((row, prev))
    return differing


def suite_results(
    suite: str, method: str, estimate_mi: Any, fresh_seed: int | None = None
) -> Iterator[dict[str, Any]]:
    manifest_suite, seed, generate = RESULT_SUITES[suite]
    if fresh_seed is not None:
        seed = fresh_seed
    for replicate, x, outcomes in generate(seed):
        datasets = [
            {"suite": manifest_suite, **row}
            for row in dataset_rows(x, outcomes, replicate=replicate, seed=seed)
        ]
        if fresh_seed is None:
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


def choose_fresh_seed(requested: int) -> int:
    """Return the requested seed, or a random one for -1. Official draws are refused."""
    seed = 1_000 + secrets.randbelow(2**31 - 2_000) if requested == -1 else requested
    # Some suites add the replicate to the seed, so neighbors can share draws.
    official = {s + r for _, s, _ in RESULT_SUITES.values() for r in range(REPLICATES)}
    if seed < 0 or official & {seed + r for r in range(REPLICATES)}:
        raise ValueError(f"Seed {seed} is negative or reuses official draws; choose another.")
    return seed


def _rmse(rows: list[dict[str, Any]]) -> float:
    return math.sqrt(sum(float(row["error_nats"]) ** 2 for row in rows) / len(rows))


def compare_fresh(saved: list[dict[str, Any]], fresh: list[dict[str, Any]]) -> str:
    """Report RMSE on the official and fresh draws, by suite and for the worst cases."""
    suites = list(dict.fromkeys(row["suite"] for row in fresh))
    missing = set(suites) - {row["suite"] for row in saved}
    if missing:
        raise ValueError(f"results.csv has no official results for {sorted(missing)}")

    def group(rows: list[dict[str, Any]], *fields: str) -> dict[tuple[str, ...], list[Any]]:
        groups: dict[tuple[str, ...], list[Any]] = {}
        for row in rows:
            groups.setdefault(tuple(str(row[field]) for field in fields), []).append(row)
        return groups

    lines = [f"{'RMSE in nats':42s} official    fresh   change"]

    def add(label: str, official: float, new: float) -> None:
        lines.append(f"{label:42s} {official:8.4f} {new:8.4f} {new - official:+8.4f}")

    official_suites, fresh_suites = group(saved, "suite"), group(fresh, "suite")
    pairs = {s: (_rmse(official_suites[s,]), _rmse(fresh_suites[s,])) for s in suites}
    for suite, pair in pairs.items():
        add(suite, *pair)
    for ranking, members in RANKINGS.items():
        if len(members) == 1 or not set(members) <= set(suites):
            continue
        ranked = [pairs[suite] for suite in members]
        add(
            f"{ranking} leaderboard score",
            *(math.sqrt(sum(v * v for v in side) / len(side)) for side in zip(*ranked)),
        )
    condition = ("suite", "case", "x_features", "informative_features")
    official_cases = group(saved, *condition)
    changes = [
        (_rmse(rows) - _rmse(official_cases[key]), key, rows)
        for key, rows in group(fresh, *condition).items()
    ]
    lines.append("Largest increases:")
    for _, key, rows in sorted(changes, key=lambda item: -item[0])[:5]:
        label = f"  {key[0]}/{key[1]} d={key[2]}" + (f" k={key[3]}" if key[3] else "")
        add(label, _rmse(official_cases[key]), _rmse(rows))
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("path", type=Path, help="Path to an estimator submission directory.")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--rankings", nargs="+", choices=tuple(RANKINGS),
        help="Run complete rankings. Defaults to the rankings in metadata.json.",
    )
    selection.add_argument(
        "--suites",
        nargs="+",
        choices=tuple(RESULT_SUITES),
        help="Run individual suites for diagnostics or parallel evaluation.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check", action="store_true", help="Compare a rerun with results.csv."
    )
    mode.add_argument(
        "--fresh-seed",
        type=int,
        nargs="?",
        const=-1,
        metavar="SEED",
        help="Run on new draws and compare errors with results.csv. Omit SEED to pick a "
        "random one, which is printed.",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=1e-6,
        help="Largest accepted difference in nats for --check (default: 1e-6).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Write generated rows to this CSV path instead of updating results.csv. "
        "With --fresh-seed, results.csv is not required when --output is set.",
    )
    args = parser.parse_args()

    meta = json.loads((args.path / "metadata.json").read_text(encoding="utf-8"))
    suites = args.suites or selected_suites(
        {**meta, "rankings": args.rankings} if args.rankings else meta
    )
    if len(set(suites)) != len(suites):
        parser.error("Select each suite only once.")
    if "rankings" in meta and not set(suites) <= set(selected_suites(meta)):
        parser.error("Requested suites must belong to rankings selected in metadata.json.")
    module = load_module(args.path / "estimator.py", f"submission_{meta['id']}")
    results_path = args.path / "results.csv"
    fresh_seed = None if args.fresh_seed is None else choose_fresh_seed(args.fresh_seed)
    needs_saved = args.check or (fresh_seed is not None and args.output is None)
    if needs_saved and not results_path.exists():
        raise FileNotFoundError(f"Missing {results_path}")
    if fresh_seed is not None:
        print(f"Fresh seed: {fresh_seed}")

    rows = []
    for suite in suites:
        for row in suite_results(suite, meta["id"], module.estimate_mi, fresh_seed):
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
    if fresh_seed is not None:
        if args.output is not None:
            write_rows(args.output, rows)
            print(f"[OK] Wrote {len(rows)} fresh-seed results to {args.output}")
        if saved and set(suites) <= {row["suite"] for row in saved}:
            print(compare_fresh(saved, rows))
        return 0
    if args.check:
        if args.output is not None:
            write_rows(args.output, rows)
            print(f"[OK] Wrote {len(rows)} rerun results to {args.output}")
        differing = find_differences(saved, rows, args.tolerance)
        for row, prev in differing:
            print(
                f"[DIFF] {'/'.join(_key(row))}: saved {'nothing' if prev is None else prev}, "
                f"rerun {row['mi_nats']}"
            )
        print(f"{len(rows) - len(differing)}/{len(rows)} results reproduced.")
        return 1 if differing else 0

    if args.output is not None:
        write_rows(args.output, rows)
        print(f"[OK] Wrote {len(rows)} results to {args.output}")
        return 0

    rows = [row for row in saved if row["suite"] not in suites] + rows
    write_rows(results_path, rows)
    print(f"[OK] Wrote {len(rows)} results to {results_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
