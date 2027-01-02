#!/usr/bin/env python3
"""Build verified JSON payload for the HighDimMI web leaderboard from raw benchmark CSVs.

Usage:
    python scripts/build_site_data.py
    python scripts/build_site_data.py --check
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from rankings import selected_suites  # noqa: E402
import _low_dim_protocol as low  # noqa: E402

BENCHMARKS_DIR = ROOT / "benchmarks"
DATA_DIR = ROOT / "data"
CHALLENGES_DIR = ROOT / "submissions" / "challenges"
ESTIMATORS_DIR = ROOT / "submissions" / "estimators"
SITE_OUT = ROOT / "site" / "src" / "generated" / "benchmark-data.json"
PUBLIC_DATA_DIR = ROOT / "site" / "public" / "data"

SUITE_FILES = {
    "fitted-models": BENCHMARKS_DIR / "fitted-models.csv",
    "additive-noise": BENCHMARKS_DIR / "non-gaussian-noise-all-methods.csv",
    "fixed-width": BENCHMARKS_DIR / "non-gaussian-noise-fixed-all-methods.csv",
    "multi-index": BENCHMARKS_DIR / "multi-index.csv",
}
VECTOR_VECTOR_FILE = BENCHMARKS_DIR / "vector-vector.csv"
LOW_DIM_FILE = BENCHMARKS_DIR / "vector-low-dim.csv"

# Metadata shown on the site for a ranked submission.
RANKED_META = (
    "id",
    "name",
    "year",
    "family",
    "origin",
    "author",
    "supported_shapes",
    "summary",
    "assumptions",
    "strengths",
    "limitations",
    "version",
    "verified_by",
)

EXPECTED_COVERAGE = 106
EXPECTED_VECTOR_COVERAGE = 16
SEED_TOLERANCE = 1e-12


def linfoot_rho(mi_nats: float) -> float:
    """Signed Linfoot informational correlation: sign(I) * sqrt(1 - exp(-2|I|))."""
    if mi_nats == 0.0:
        return 0.0
    mag = math.sqrt(max(0.0, 1.0 - math.exp(-2.0 * abs(mi_nats))))
    return mag if mi_nats >= 0.0 else -mag


def read_suite_rows(
    suite_id: str, path: Path, *, combined: bool = False
) -> list[dict[str, Any]]:
    """Read and validate one suite. Combined files hold several, in a suite column."""
    rows: list[dict[str, Any]] = []
    seen_keys: set[tuple[Any, ...]] = set()
    truth_by_dataset: dict[tuple[Any, ...], float] = {}

    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for line_no, raw in enumerate(reader, start=2):
            if combined and raw["suite"] != suite_id:
                continue
            case = raw["case"].strip()
            replicate = int(raw["replicate"])
            seed = int(raw["seed"])
            n_samples = int(raw["n_samples"])
            x_features = int(raw["x_features"])
            y_features = int(raw["y_features"])
            informative_features = (
                int(raw["informative_features"])
                if raw.get("informative_features") not in (None, "")
                else None
            )
            noise_features = (
                int(raw["noise_features"])
                if raw.get("noise_features") not in (None, "")
                else None
            )
            noise_fraction = (
                float(raw["noise_fraction"])
                if raw.get("noise_fraction") not in (None, "")
                else None
            )
            method = raw["method"].strip()
            backend = (raw.get("backend") or "").strip()
            true_mi = float(raw["true_mi_nats"])
            mi_nats = float(raw["mi_nats"])
            error_nats = float(raw["error_nats"])
            wall_time_s = (
                float(raw["wall_time_s"])
                if raw.get("wall_time_s") not in (None, "")
                else None
            )

            if not (math.isfinite(true_mi) and math.isfinite(mi_nats) and math.isfinite(error_nats)):
                raise ValueError(f"Non-finite value in {path.name}:{line_no}")
            if wall_time_s is not None and (not math.isfinite(wall_time_s) or wall_time_s < 0.0):
                raise ValueError(f"Invalid wall_time_s in {path.name}:{line_no}")
            if abs((mi_nats - true_mi) - error_nats) > 1e-12:
                raise ValueError(
                    f"Signed error mismatch in {path.name}:{line_no}: "
                    f"{mi_nats - true_mi} vs {error_nats}"
                )

            ds_key = (suite_id, case, x_features, informative_features, replicate, seed)
            row_key = ds_key + (method,)
            if row_key in seen_keys:
                raise ValueError(f"Duplicate row key {row_key} in {path.name}:{line_no}")
            seen_keys.add(row_key)

            if ds_key in truth_by_dataset:
                if abs(truth_by_dataset[ds_key] - true_mi) > 1e-12:
                    raise ValueError(f"Inconsistent true_mi_nats for {ds_key}")
            else:
                truth_by_dataset[ds_key] = true_mi

            rows.append(
                {
                    "suite": suite_id,
                    "case": case,
                    "replicate": replicate,
                    "seed": seed,
                    "n_samples": n_samples,
                    "x_features": x_features,
                    "y_features": y_features,
                    "informative_features": informative_features,
                    "noise_features": noise_features,
                    "noise_fraction": noise_fraction,
                    "method": method,
                    "backend": backend,
                    "true_mi_nats": true_mi,
                    "mi_nats": mi_nats,
                    "error_nats": error_nats,
                    "wall_time_s": wall_time_s,
                }
            )
    return rows


def rmse(errors: list[float]) -> float:
    return math.sqrt(sum(e * e for e in errors) / len(errors))


def mae(errors: list[float]) -> float:
    return sum(abs(e) for e in errors) / len(errors)


def mean(vals: list[float]) -> float:
    return sum(vals) / len(vals)


def read_manifest_summary(path: Path) -> dict[str, Any]:
    total = 0
    by_suite: dict[str, int] = defaultdict(int)
    sample_hashes: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            total += 1
            by_suite[row["suite"]] += 1
            if row["suite"] == "benchmark-models" and row["replicate"] == "0":
                sample_hashes.append(
                    {
                        "case": row["case"],
                        "seed": int(row["seed"]),
                        "n_samples": int(row["n_samples"]),
                        "x_features": int(row["x_features"]),
                        "sha256": row["dataset_sha256"],
                    }
                )
    return {
        "total_datasets": total,
        "by_suite": dict(by_suite),
        "models_rep0_hashes": sample_hashes,
    }


def read_challenges(root: Path) -> list[dict[str, Any]]:
    """Collect community challenges for display. They never affect the ranking."""
    fields = ("id", "name", "author", "family", "summary", "challenge", "true_mi_nats", "status")
    challenges = []
    for path in sorted(root.glob("*/metadata.json")):
        meta = json.loads(path.read_text(encoding="utf-8"))
        if meta["status"] != "rejected":
            entry = {field: meta.get(field) for field in fields}
            # Keep explicit distribution types when supplied by a challenge.
            entry.update({field: meta[field] for field in ("x_kind", "y_kind") if field in meta})
            challenges.append({"folder": path.parent.name, **entry})
    return challenges


def _dataset_truths(
    rows: list[dict[str, Any]], *, include_seed: bool = True
) -> dict[tuple[Any, ...], float]:
    fields: tuple[str, ...] = (
        ("case", "replicate", "seed", "n_samples", "x_features", "y_features", "informative_features")
        if include_seed
        else ("case", "replicate", "n_samples", "x_features", "y_features", "informative_features")
    )
    return {tuple(r[f] for f in fields): r["true_mi_nats"] for r in rows}


def low_dim_references(suite: str) -> dict[tuple[Any, ...], float]:
    """Derive coverage from the protocol independently of any estimator results."""
    pattern = low.PATTERNS[low.SUITES.index(suite)]
    return {
        (case, rep, low.SEED, low.SAMPLES, low.PREDICTORS, width, None): truth
        for case, width, truth in low.conditions(pattern)
        for rep in range(low.REPEATS)
    }


def low_dim_leaderboard(rows_by_suite, method_meta):
    """Score only complete low-dimensional submissions, independently of scalar coverage."""
    results = []
    methods = sorted({row["method"] for suite in low.SUITES for row in rows_by_suite[suite]})
    for method in methods:
        meta = method_meta[method]
        suites = {}
        cases = []
        for suite, pattern in zip(low.SUITES, low.PATTERNS):
            rows = [r for r in rows_by_suite[suite] if r["method"] == method]
            expected = low_dim_references(suite)
            actual = _dataset_truths(rows)
            if len(rows) != len(expected) or actual.keys() != expected.keys():
                raise ValueError(f"{method}: incomplete or mismatched {suite} coverage")
            if any(abs(actual[key] - truth) > 1e-12 for key, truth in expected.items()):
                raise ValueError(f"{method}: {suite} true MI differs from the benchmark")
            suites[pattern] = rmse([row["error_nats"] for row in rows])
            for case, width, truth in low.conditions(pattern):
                matched = [row for row in rows if row["case"] == case]
                cases.append({
                    "pattern": pattern,
                    "family": case.split("-")[0],
                    "width": width,
                    "true_mi_nats": truth,
                    "mean_mi_nats": mean([row["mi_nats"] for row in matched]),
                    "rmse_nats": rmse([row["error_nats"] for row in matched]),
                })
        scores = list(suites.values())
        results.append({
            "method": method,
            "name": meta["name"],
            "author": meta.get("author", "Unknown"),
            "coverage_count": len(cases) * low.REPEATS,
            "equal_suite_rmse_nats": math.sqrt(mean([value**2 for value in scores])),
            "geom_mean_rmse_nats": math.prod(scores) ** (1 / len(scores)),
            "max_suite_rmse_nats": max(scores),
            "suite_rmse_nats": suites,
            "cases": cases,
        })
    return sorted(results, key=lambda row: row["equal_suite_rmse_nats"])


def _read_fresh_summary(
    folder: Path,
    method_id: str,
    official: dict[str, list[dict[str, Any]]],
    selected: set[str],
    *,
    legacy: bool,
) -> dict[str, Any] | None:
    """Validate fresh results for selected suites and report the scalar score when available."""
    fresh_path = folder / "fresh_results.csv"
    if not fresh_path.exists():
        return None
    official_seeds = {
        int(r["seed"]) + int(r["replicate"])
        for rows in official.values()
        for r in rows
    }
    official_seeds.update(low.SEED + r for r in range(low.REPEATS))
    suite_mses: list[float] = []
    fresh_seeds: set[int] = set()
    with fresh_path.open(encoding="utf-8", newline="") as file:
        found = {row["suite"] for row in csv.DictReader(file)}
    if legacy:
        selected = set(SUITE_FILES) | (found & {"vector-vector"})
    unexpected = found - selected
    if unexpected:
        raise ValueError(f"{folder.name}: unselected fresh suites {sorted(unexpected)}")
    for suite in official:
        if suite not in selected:
            continue
        rows = read_suite_rows(suite, fresh_path, combined=True)
        if {r["method"] for r in rows} - {method_id}:
            raise ValueError(f"{folder.name}: fresh_results.csv names another method")
        expected = _dataset_truths(official[suite], include_seed=False)
        actual = _dataset_truths(rows, include_seed=False)
        if len(rows) != len(expected) or actual.keys() != expected.keys():
            raise ValueError(
                f"{folder.name}: fresh_results.csv {suite} must cover all "
                f"{len(expected)} conditions"
            )
        if any(abs(actual[key] - truth) > 1e-9 for key, truth in expected.items()):
            raise ValueError(f"{folder.name}: fresh_results.csv {suite} true MI differs")
        for r in rows:
            s = int(r["seed"])
            fresh_seeds.add(s)
            if (s + int(r["replicate"])) in official_seeds or s in official_seeds:
                raise ValueError(
                    f"{folder.name}: fresh_results.csv seed {s} overlaps official seeds"
                )
        if suite in SUITE_FILES:
            errs = [r["error_nats"] for r in rows]
            suite_mses.append(sum(e * e for e in errs) / len(errs))
    if not suite_mses:
        return None
    return {
        "fresh_equal_suite_rmse_nats": math.sqrt(sum(suite_mses) / len(suite_mses)),
        "fresh_seed": min(fresh_seeds) if fresh_seeds else None,
    }


def verify_results(folder, meta, official):
    """Check all saved rows against the selected rankings and authoritative references."""
    results = folder / "results.csv"
    saved_rows = {suite: [] for suite in official}
    selected = set(selected_suites(meta))
    with results.open(encoding="utf-8", newline="") as file:
        found = {row["suite"] for row in csv.DictReader(file)}
    if found - set(official):
        raise ValueError(f"{folder.name}: unknown suites {sorted(found - set(official))}")
    if "rankings" in meta and found - selected:
        raise ValueError(f"{folder.name}: results include unselected suites {sorted(found - selected)}")
    if "rankings" not in meta and found.intersection(low.SUITES):
        raise ValueError(f"{folder.name}: select vector-low-dim in rankings")
    for suite, official_rows in official.items():
        if suite not in selected and not (suite == "vector-vector" and "rankings" not in meta):
            continue
        rows = read_suite_rows(suite, results, combined=True)
        if suite == "vector-vector" and not rows and "rankings" not in meta:
            continue
        if {r["method"] for r in rows} - {meta["id"]}:
            raise ValueError(f"{folder.name}: results.csv names another method")
        expected = (
            low_dim_references(suite) if suite in low.SUITES else _dataset_truths(official_rows)
        )
        actual = _dataset_truths(rows)
        if len(rows) != len(expected) or actual.keys() != expected.keys():
            raise ValueError(
                f"{folder.name}: {suite} results must cover exactly the "
                f"{len(expected)} official datasets"
            )
        if any(abs(actual[key] - truth) > 1e-9 for key, truth in expected.items()):
            raise ValueError(f"{folder.name}: {suite} true MI differs from the benchmark")
        saved_rows[suite].extend(rows)
    return saved_rows


def read_estimators(
    root: Path, official: dict[str, list[dict[str, Any]]], known_ids: set[str]
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]], dict[str, dict[str, Any]]]:
    """Read verified estimator submissions: catalog entries, result rows, and fresh summaries.

    Require full coverage within each selected ranking. Legacy vector results are optional.
    """
    entries: list[dict[str, Any]] = []
    rows_by_suite: dict[str, list[dict[str, Any]]] = {suite: [] for suite in official}
    fresh_by_method: dict[str, dict[str, Any]] = {}
    for path in sorted(root.glob("*/metadata.json")):
        folder = path.parent
        meta = json.loads(path.read_text(encoding="utf-8"))
        if meta["status"] not in ("verified", "verified_archived"):
            print(f"[INFO] {folder.name}: {meta['status']}, not ranked.")
            continue
        missing = [field for field in RANKED_META if not meta.get(field)]
        if missing:
            raise ValueError(f"{folder.name}: metadata.json needs {missing} to be ranked")
        if meta["id"] in known_ids:
            raise ValueError(f"{folder.name}: method id '{meta['id']}' is already used")
        known_ids = known_ids | {meta["id"]}

        results = folder / "results.csv"
        if not results.exists():
            raise FileNotFoundError(
                f"{folder.name} is verified but has no results.csv; run "
                f"scripts/run_submission.py on it"
            )
        selected = set(selected_suites(meta))
        verified = verify_results(folder, meta, official)
        for suite, rows in verified.items():
            rows_by_suite[suite].extend(rows)
        fresh_summary = _read_fresh_summary(
            folder, meta["id"], official, selected, legacy="rankings" not in meta
        )
        if fresh_summary is not None:
            fresh_by_method[meta["id"]] = fresh_summary
        entries.append(
            {
                "author_handle": "",
                "rank_invariant": False,
                "paper_id": "",
                **meta,
                "verification_status": meta["status"],
                "code_path": f"submissions/estimators/{folder.name}/estimator.py",
            }
        )
    return entries, rows_by_suite, fresh_by_method


def official_rows():
    rows = {
        suite_id: read_suite_rows(suite_id, path)
        for suite_id, path in (*SUITE_FILES.items(), ("vector-vector", VECTOR_VECTOR_FILE))
    }
    for suite in low.SUITES:
        rows[suite] = read_suite_rows(suite, LOW_DIM_FILE, combined=True)
    return rows


def build_payload() -> dict[str, Any]:
    literature = json.loads((DATA_DIR / "literature.json").read_text(encoding="utf-8"))
    methods_catalog = json.loads((DATA_DIR / "methods_catalog.json").read_text(encoding="utf-8"))
    benchmarks_catalog = json.loads(
        (DATA_DIR / "benchmarks_catalog.json").read_text(encoding="utf-8")
    )
    method_meta = {m["id"]: m for m in methods_catalog["methods"]}

    rows_by_suite = official_rows()
    submitted, submitted_rows, fresh_by_method = read_estimators(
        ESTIMATORS_DIR, rows_by_suite, set(method_meta)
    )
    method_meta.update((entry["id"], entry) for entry in submitted)
    for suite_id, rows in submitted_rows.items():
        rows_by_suite[suite_id].extend(rows)

    all_rows = [row for suite_id in SUITE_FILES for row in rows_by_suite[suite_id]]
    vector_rows = rows_by_suite["vector-vector"]
    vector_methods_seen = {r["method"] for r in vector_rows}
    low_dim = low_dim_leaderboard(rows_by_suite, method_meta)

    methods_seen = sorted({r["method"] for r in all_rows})
    missing_meta = [m for m in methods_seen if m not in method_meta]
    if missing_meta:
        raise ValueError(f"Methods missing from data/methods_catalog.json: {missing_meta}")

    # Build leaderboard summary per method
    leaderboard: list[dict[str, Any]] = []
    for m_id in methods_seen:
        m_rows = [r for r in all_rows if r["method"] == m_id]
        if len(m_rows) != EXPECTED_COVERAGE:
            raise ValueError(f"Coverage mismatch for {m_id}: {len(m_rows)} != {EXPECTED_COVERAGE}")

        suite_metrics: dict[str, dict[str, float]] = {}
        for s_id in ("fitted-models", "additive-noise", "fixed-width", "multi-index"):
            s_rows = [r for r in m_rows if r["suite"] == s_id]
            s_errs = [r["error_nats"] for r in s_rows]
            null_rows = [r for r in s_rows if r["true_mi_nats"] == 0.0]
            null_errs = [r["error_nats"] for r in null_rows]
            suite_metrics[s_id] = {
                "rmse_nats": rmse(s_errs),
                "mse_nats2": sum(e * e for e in s_errs) / len(s_errs),
                "mae_nats": mae(s_errs),
                "bias_nats": mean(s_errs),
                "null_rmse_nats": rmse(null_errs),
                "null_bias_nats": mean(null_errs),
                "count": len(s_rows),
            }

        m_mse = suite_metrics["fitted-models"]["mse_nats2"]
        a_mse = suite_metrics["additive-noise"]["mse_nats2"]
        f_mse = suite_metrics["fixed-width"]["mse_nats2"]
        mi_mse = suite_metrics["multi-index"]["mse_nats2"]
        m_rmse = suite_metrics["fitted-models"]["rmse_nats"]
        a_rmse = suite_metrics["additive-noise"]["rmse_nats"]
        f_rmse = suite_metrics["fixed-width"]["rmse_nats"]
        mi_rmse = suite_metrics["multi-index"]["rmse_nats"]

        equal_suite_rmse = math.sqrt((m_mse + a_mse + f_mse + mi_mse) / 4.0)
        geom_mean_rmse = (m_rmse * a_rmse * f_rmse * mi_rmse) ** 0.25
        max_suite_rmse = max(m_rmse, a_rmse, f_rmse, mi_rmse)
        equal_suite_mae = (
            suite_metrics["fitted-models"]["mae_nats"]
            + suite_metrics["additive-noise"]["mae_nats"]
            + suite_metrics["fixed-width"]["mae_nats"]
            + suite_metrics["multi-index"]["mae_nats"]
        ) / 4.0
        equal_suite_null_rmse = math.sqrt(
            (
                suite_metrics["fitted-models"]["null_rmse_nats"] ** 2
                + suite_metrics["additive-noise"]["null_rmse_nats"] ** 2
                + suite_metrics["fixed-width"]["null_rmse_nats"] ** 2
                + suite_metrics["multi-index"]["null_rmse_nats"] ** 2
            )
            / 4.0
        )

        # Signed bias across positive-MI conditions (for diagnostic display)
        pos_rows = [r for r in m_rows if r["true_mi_nats"] > 0.0]
        mean_signed_bias_pos = mean([r["error_nats"] for r in pos_rows])

        # Dedicated Vector-Vector track (13 vector-capable methods, scalar-Y methods get None)
        vv_rows = [r for r in vector_rows if r["method"] == m_id]
        vv_supported = m_id in vector_methods_seen
        if vv_supported and len(vv_rows) != EXPECTED_VECTOR_COVERAGE:
            raise ValueError(
                f"Vector-vector coverage mismatch for {m_id}: "
                f"{len(vv_rows)} != {EXPECTED_VECTOR_COVERAGE}"
            )
        vv_errs = [r["error_nats"] for r in vv_rows]
        vv_null_errs = [r["error_nats"] for r in vv_rows if r["true_mi_nats"] == 0.0]
        vv_rmse = rmse(vv_errs) if vv_supported else None
        vv_null_rmse = rmse(vv_null_errs) if vv_supported and vv_null_errs else None
        vv_null_bias = mean(vv_null_errs) if vv_supported and vv_null_errs else None

        wall_times = [r["wall_time_s"] for r in m_rows if r.get("wall_time_s") is not None]
        median_wall_time_s = round(statistics.median(wall_times), 3) if wall_times else None
        fresh_info = fresh_by_method.get(m_id)
        fresh_rmse = fresh_info["fresh_equal_suite_rmse_nats"] if fresh_info else None
        fresh_delta = (fresh_rmse - equal_suite_rmse) if fresh_rmse is not None else None
        fresh_seed = fresh_info["fresh_seed"] if fresh_info else None

        meta = method_meta[m_id]
        leaderboard.append(
            {
                "method": m_id,
                "name": meta["name"],
                "year": meta.get("year", 2026),
                "family": meta["family"],
                "origin": meta["origin"],
                "author": meta.get("author", "Unknown"),
                "author_handle": meta.get("author_handle", ""),
                "supported_shapes": meta["supported_shapes"],
                "rank_invariant": meta["rank_invariant"],
                "verification_status": meta["verification_status"],
                "verified_by": meta["verified_by"],
                "version": meta["version"],
                "overall_equal_suite_rmse_nats": equal_suite_rmse,
                "overall_geom_mean_rmse_nats": geom_mean_rmse,
                "overall_max_suite_rmse_nats": max_suite_rmse,
                "overall_equal_suite_mae_nats": equal_suite_mae,
                "overall_null_rmse_nats": equal_suite_null_rmse,
                "positive_bias_nats": mean_signed_bias_pos,
                "models_rmse_nats": m_rmse,
                "additive_rmse_nats": a_rmse,
                "fixed_rmse_nats": f_rmse,
                "multi_index_rmse_nats": mi_rmse,
                "vector_vector_supported": vv_supported,
                "vector_vector_rmse_nats": vv_rmse,
                "vector_vector_null_rmse_nats": vv_null_rmse,
                "vector_vector_null_bias_nats": vv_null_bias,
                "vector_vector_count": len(vv_rows),
                "models_null_rmse_nats": suite_metrics["fitted-models"]["null_rmse_nats"],
                "additive_null_rmse_nats": suite_metrics["additive-noise"]["null_rmse_nats"],
                "fixed_null_rmse_nats": suite_metrics["fixed-width"]["null_rmse_nats"],
                "multi_index_null_rmse_nats": suite_metrics["multi-index"]["null_rmse_nats"],
                "models_null_bias_nats": suite_metrics["fitted-models"]["null_bias_nats"],
                "additive_null_bias_nats": suite_metrics["additive-noise"]["null_bias_nats"],
                "fixed_null_bias_nats": suite_metrics["fixed-width"]["null_bias_nats"],
                "multi_index_null_bias_nats": suite_metrics["multi-index"]["null_bias_nats"],
                "coverage_count": len(m_rows),
                "coverage_expected": EXPECTED_COVERAGE,
                "wall_time_s": median_wall_time_s,
                "peak_rss_mb": None,
                "fresh_equal_suite_rmse_nats": fresh_rmse,
                "fresh_delta_nats": fresh_delta,
                "fresh_seed": fresh_seed,
                "summary": meta["summary"],
                "assumptions": meta["assumptions"],
                "strengths": meta["strengths"],
                "limitations": meta["limitations"],
                "paper_id": meta["paper_id"],
                "code_path": meta["code_path"],
            }
        )

    leaderboard.sort(key=lambda r: r["overall_equal_suite_rmse_nats"])
    for idx, entry in enumerate(leaderboard, start=1):
        entry["rank"] = idx

    # Build fitted-models matrix (method x case) and per-case frontier
    case_order = [c["id"] for c in benchmarks_catalog["fitted_model_cases"]]
    fitted_rows = rows_by_suite["fitted-models"]
    fitted_matrix: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    per_case_frontier: list[dict[str, Any]] = []

    for case_info in benchmarks_catalog["fitted_model_cases"]:
        c_id = case_info["id"]
        best_entry = None
        for m_id in methods_seen:
            c_rows = [r for r in fitted_rows if r["method"] == m_id and r["case"] == c_id]
            est_vals = [r["mi_nats"] for r in c_rows]
            err_vals = [r["error_nats"] for r in c_rows]
            truth = c_rows[0]["true_mi_nats"]
            mean_est = mean(est_vals)
            bias = mean(err_vals)
            c_rmse = rmse(err_vals)
            c_mae = mae(err_vals)
            sd = statistics.stdev(est_vals) if len(est_vals) > 1 else 0.0
            rel_err_pct = (100.0 * bias / truth) if truth > 0.0 else None

            cell = {
                "true_mi_nats": truth,
                "true_linfoot_rho": linfoot_rho(truth),
                "mean_mi_nats": mean_est,
                "mean_linfoot_rho": linfoot_rho(mean_est),
                "bias_nats": bias,
                "rmse_nats": c_rmse,
                "mae_nats": c_mae,
                "sd_nats": sd,
                "signed_rel_error_pct": rel_err_pct,
                "replicates": est_vals,
            }
            fitted_matrix[m_id][c_id] = cell
            if best_entry is None or c_rmse < best_entry["rmse_nats"]:
                best_entry = {
                    "case": c_id,
                    "case_name": case_info["name"],
                    "true_mi_nats": truth,
                    "true_linfoot_rho": linfoot_rho(truth),
                    "winner_method": m_id,
                    "winner_name": method_meta[m_id]["name"],
                    "winner_family": method_meta[m_id]["family"],
                    "mean_mi_nats": mean_est,
                    "rmse_nats": c_rmse,
                    "bias_nats": bias,
                    "signed_rel_error_pct": rel_err_pct,
                    "challenge": case_info["challenge"],
                }
        if best_entry is not None:
            per_case_frontier.append(best_entry)

    # Build multi-index matrix (method x case) and frontier
    multi_rows = rows_by_suite["multi-index"]
    multi_index_matrix: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    multi_index_frontier: list[dict[str, Any]] = []
    null_by_method = {row["method"]: row["overall_null_rmse_nats"] for row in leaderboard}

    for case_info in benchmarks_catalog["multi_index_cases"]:
        c_id = case_info["id"]
        best_entry = None
        best_cal_entry = None
        for m_id in methods_seen:
            c_rows = [r for r in multi_rows if r["method"] == m_id and r["case"] == c_id]
            est_vals = [r["mi_nats"] for r in c_rows]
            err_vals = [r["error_nats"] for r in c_rows]
            truth = c_rows[0]["true_mi_nats"]
            mean_est = mean(est_vals)
            bias = mean(err_vals)
            c_rmse = rmse(err_vals)
            c_mae = mae(err_vals)
            sd = statistics.stdev(est_vals) if len(est_vals) > 1 else 0.0
            rel_err_pct = (100.0 * bias / truth) if truth > 0.0 else None

            cell = {
                "true_mi_nats": truth,
                "true_linfoot_rho": linfoot_rho(truth),
                "mean_mi_nats": mean_est,
                "mean_linfoot_rho": linfoot_rho(mean_est),
                "bias_nats": bias,
                "rmse_nats": c_rmse,
                "mae_nats": c_mae,
                "sd_nats": sd,
                "signed_rel_error_pct": rel_err_pct,
                "replicates": est_vals,
            }
            multi_index_matrix[m_id][c_id] = cell
            cand = {
                "case": c_id,
                "case_name": case_info["name"],
                "true_mi_nats": truth,
                "true_linfoot_rho": linfoot_rho(truth),
                "winner_method": m_id,
                "winner_name": method_meta[m_id]["name"],
                "winner_family": method_meta[m_id]["family"],
                "winner_null_rmse_nats": null_by_method[m_id],
                "mean_mi_nats": mean_est,
                "rmse_nats": c_rmse,
                "bias_nats": bias,
                "signed_rel_error_pct": rel_err_pct,
                "challenge": case_info["challenge"],
            }
            if best_entry is None or c_rmse < best_entry["rmse_nats"]:
                best_entry = cand
            if null_by_method[m_id] < 0.05 and (
                best_cal_entry is None or c_rmse < best_cal_entry["rmse_nats"]
            ):
                best_cal_entry = cand
        chosen = best_cal_entry or best_entry
        if chosen is not None:
            multi_index_frontier.append(chosen)

    # Build vector-vector matrix (13 vector-capable methods x 8 cases) and frontier
    vector_vector_matrix: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    vector_vector_frontier: list[dict[str, Any]] = []
    vv_null_by_method = {
        method: rmse([r["error_nats"] for r in vector_rows
                      if r["method"] == method and r["true_mi_nats"] == 0])
        for method in vector_methods_seen
    }

    for case_info in benchmarks_catalog["vector_vector_cases"]:
        c_id = case_info["id"]
        best_entry = None
        best_cal_entry = None
        for m_id in sorted(vector_methods_seen):
            c_rows = [r for r in vector_rows if r["method"] == m_id and r["case"] == c_id]
            est_vals = [r["mi_nats"] for r in c_rows]
            err_vals = [r["error_nats"] for r in c_rows]
            truth = c_rows[0]["true_mi_nats"]
            mean_est = mean(est_vals)
            bias = mean(err_vals)
            c_rmse = rmse(err_vals)
            c_mae = mae(err_vals)
            sd = statistics.stdev(est_vals) if len(est_vals) > 1 else 0.0
            rel_err_pct = (100.0 * bias / truth) if truth > 0.0 else None

            cell = {
                "true_mi_nats": truth,
                "true_linfoot_rho": linfoot_rho(truth),
                "mean_mi_nats": mean_est,
                "mean_linfoot_rho": linfoot_rho(mean_est),
                "bias_nats": bias,
                "rmse_nats": c_rmse,
                "mae_nats": c_mae,
                "sd_nats": sd,
                "signed_rel_error_pct": rel_err_pct,
                "replicates": est_vals,
            }
            vector_vector_matrix[m_id][c_id] = cell
            cand = {
                "case": c_id,
                "case_name": case_info["name"],
                "true_mi_nats": truth,
                "true_linfoot_rho": linfoot_rho(truth),
                "winner_method": m_id,
                "winner_name": method_meta[m_id]["name"],
                "winner_family": method_meta[m_id]["family"],
                "winner_null_rmse_nats": vv_null_by_method[m_id],
                "mean_mi_nats": mean_est,
                "rmse_nats": c_rmse,
                "bias_nats": bias,
                "signed_rel_error_pct": rel_err_pct,
                "challenge": case_info["challenge"],
            }
            if best_entry is None or c_rmse < best_entry["rmse_nats"]:
                best_entry = cand
            if (vv_null_by_method[m_id] is not None and vv_null_by_method[m_id] < 0.05) and (
                best_cal_entry is None or c_rmse < best_cal_entry["rmse_nats"]
            ):
                best_cal_entry = cand
        chosen = best_cal_entry or best_entry
        if chosen is not None:
            vector_vector_frontier.append(chosen)

    # Build additive-noise curves: channel -> method -> list of points by x_features
    additive_curves: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    add_rows = rows_by_suite["additive-noise"]
    for ch in benchmarks_catalog["noise_channels"]:
        ch_id = ch["id"]
        for m_id in methods_seen:
            for width in (16, 64, 256, 1024):
                pts = [
                    r
                    for r in add_rows
                    if r["case"] == ch_id and r["method"] == m_id and r["x_features"] == width
                ]
                est_vals = [r["mi_nats"] for r in pts]
                err_vals = [r["error_nats"] for r in pts]
                truth = pts[0]["true_mi_nats"]
                bias = mean(err_vals)
                additive_curves[ch_id][m_id].append(
                    {
                        "x_features": width,
                        "informative_features": pts[0]["informative_features"],
                        "noise_fraction": pts[0]["noise_fraction"],
                        "true_mi_nats": truth,
                        "mean_mi_nats": mean(est_vals),
                        "bias_nats": bias,
                        "rmse_nats": rmse(err_vals),
                        "signed_rel_error_pct": (100.0 * bias / truth) if truth > 0.0 else None,
                        "replicates": est_vals,
                    }
                )

    # Build fixed-width curves: channel -> method -> list of points by informative_features
    fixed_curves: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    fix_rows = rows_by_suite["fixed-width"]
    for ch in benchmarks_catalog["noise_channels"]:
        ch_id = ch["id"]
        inf_counts = [0] if ch_id == "independent" else [1024, 512, 256, 64, 16, 1]
        for m_id in methods_seen:
            for inf_k in inf_counts:
                pts = [
                    r
                    for r in fix_rows
                    if r["case"] == ch_id
                    and r["method"] == m_id
                    and r["informative_features"] == inf_k
                ]
                est_vals = [r["mi_nats"] for r in pts]
                err_vals = [r["error_nats"] for r in pts]
                truth = pts[0]["true_mi_nats"]
                bias = mean(err_vals)
                fixed_curves[ch_id][m_id].append(
                    {
                        "x_features": 1024,
                        "informative_features": inf_k,
                        "noise_fraction": pts[0]["noise_fraction"],
                        "true_mi_nats": truth,
                        "mean_mi_nats": mean(est_vals),
                        "bias_nats": bias,
                        "rmse_nats": rmse(err_vals),
                        "signed_rel_error_pct": (100.0 * bias / truth) if truth > 0.0 else None,
                        "replicates": est_vals,
                    }
                )

    manifest_summary = read_manifest_summary(BENCHMARKS_DIR / "dataset-manifest.csv")

    # Build chronological history and best-so-far frontier across years (1948 -> 2026)
    chronological = sorted(
        leaderboard,
        key=lambda r: (r["year"], r["overall_equal_suite_rmse_nats"]),
    )
    best_so_far = float("inf")
    historical_points: list[dict[str, Any]] = []
    for entry in chronological:
        score = entry["overall_equal_suite_rmse_nats"]
        is_record = score < best_so_far - 1e-12
        if is_record:
            best_so_far = score
        historical_points.append(
            {
                "year": entry["year"],
                "method": entry["method"],
                "name": entry["name"],
                "author": entry["author"],
                "family": entry["family"],
                "origin": entry["origin"],
                "overall_rmse_nats": score,
                "models_rmse_nats": entry["models_rmse_nats"],
                "additive_rmse_nats": entry["additive_rmse_nats"],
                "fixed_rmse_nats": entry["fixed_rmse_nats"],
                "multi_index_rmse_nats": entry["multi_index_rmse_nats"],
                "vector_vector_rmse_nats": entry["vector_vector_rmse_nats"],
                "null_rmse_nats": entry["overall_null_rmse_nats"],
                "is_record": is_record,
                "frontier_rmse_nats": best_so_far,
            }
        )

    return {
        "meta": {
            "benchmark_version": "0.3.0",
            "protocol_status": "Public Development Benchmark",
            "snapshot_date": "2027-01-02",
            "maintainer": "Jeremy Couthures",
            "total_evaluations": len(all_rows) + len(vector_rows) + sum(r["coverage_count"] for r in low_dim),
            "low_dim_evaluations": sum(r["coverage_count"] for r in low_dim),
            "core_evaluations": len(all_rows),
            "vector_vector_evaluations": len(vector_rows),
            "method_count": len(leaderboard),
            "vector_method_count": len(vector_methods_seen),
            "suite_count": 5 + len(low.SUITES),
            "replicates_per_condition": 2,
            "coverage_expected": EXPECTED_COVERAGE,
            "vector_coverage_expected": EXPECTED_VECTOR_COVERAGE,
            "manifest": manifest_summary,
        },
        "leaderboard": leaderboard,
        "low_dim_leaderboard": low_dim,
        "vector_only": [
            {"method": method, "name": method_meta[method]["name"],
             "rmse_nats": rmse([r["error_nats"] for r in vector_rows if r["method"] == method]),
             "null_rmse_nats": vv_null_by_method[method]}
            for method in sorted(vector_methods_seen - set(methods_seen))
        ],
        "historical_points": historical_points,
        "case_order": case_order,
        "fitted_matrix": {m: dict(v) for m, v in fitted_matrix.items()},
        "per_case_frontier": per_case_frontier,
        "multi_index_matrix": {m: dict(v) for m, v in multi_index_matrix.items()},
        "multi_index_frontier": multi_index_frontier,
        "vector_vector_matrix": {m: dict(v) for m, v in vector_vector_matrix.items()},
        "vector_vector_frontier": vector_vector_frontier,
        "additive_curves": {ch: dict(v) for ch, v in additive_curves.items()},
        "fixed_curves": {ch: dict(v) for ch, v in fixed_curves.items()},
        "benchmarks": benchmarks_catalog,
        "challenges": read_challenges(CHALLENGES_DIR),
        "literature": literature,
    }


def check_against_seed(payload: dict[str, Any], seed_csv: Path) -> None:
    if not seed_csv.exists():
        print(f"[INFO] Seed CSV not found at {seed_csv}; skipping external seed cross-check.")
        return
    by_method = {row["method"]: row for row in payload["leaderboard"]}
    with seed_csv.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            m = row["method"]
            calc = by_method[m]
            for col in (
                "models_rmse_nats",
                "additive_rmse_nats",
                "fixed_rmse_nats",
                "models_null_rmse_nats",
                "additive_null_rmse_nats",
                "fixed_null_rmse_nats",
            ):
                expected = float(row[col])
                actual = float(calc[col])
                if abs(expected - actual) > SEED_TOLERANCE:
                    raise AssertionError(
                        f"Mismatch for {m}.{col}: expected {expected}, got {actual}"
                    )
    print(f"[OK] All archived methods match archived 3-suite values in {seed_csv.name} within {SEED_TOLERANCE:.0e}.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build verified HighDimMI web data JSON.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate calculations against seed leaderboard CSV if present.",
    )
    parser.add_argument(
        "--seed-csv",
        type=Path,
        default=ROOT.parent / "HighDimMI_leaderboard_seed.csv",
        help="Optional path to HighDimMI_leaderboard_seed.csv for cross-checking.",
    )
    args = parser.parse_args()

    payload = build_payload()
    if args.check:
        check_against_seed(payload, args.seed_csv)

    SITE_OUT.parent.mkdir(parents=True, exist_ok=True)
    json_text = json.dumps(payload, indent=2)
    SITE_OUT.write_text(json_text, encoding="utf-8")

    # Also export public machine-readable JSON & CSV for direct download and Dataset Search
    PUBLIC_DATA_DIR.mkdir(parents=True, exist_ok=True)
    (PUBLIC_DATA_DIR / "benchmark-data.json").write_text(json_text, encoding="utf-8")
    csv_cols = [
        "rank",
        "method",
        "name",
        "year",
        "family",
        "author",
        "author_handle",
        "overall_equal_suite_rmse_nats",
        "overall_geom_mean_rmse_nats",
        "overall_max_suite_rmse_nats",
        "overall_equal_suite_mae_nats",
        "overall_null_rmse_nats",
        "models_rmse_nats",
        "multi_index_rmse_nats",
        "additive_rmse_nats",
        "fixed_rmse_nats",
        "vector_vector_rmse_nats",
        "models_null_rmse_nats",
        "multi_index_null_rmse_nats",
        "additive_null_rmse_nats",
        "fixed_null_rmse_nats",
        "vector_vector_null_rmse_nats",
        "coverage_count",
        "coverage_expected",
        "wall_time_s",
        "fresh_equal_suite_rmse_nats",
        "fresh_delta_nats",
        "fresh_seed",
        "verification_status",
        "verified_by",
    ]
    with (PUBLIC_DATA_DIR / "leaderboard.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_cols, extrasaction="ignore")
        writer.writeheader()
        for row in payload["leaderboard"]:
            writer.writerow(row)

    with (PUBLIC_DATA_DIR / "vector-low-dim.csv").open("w", encoding="utf-8", newline="") as f:
        fields = ["rank", "method", "name", "author", "coverage_count", "equal_suite_rmse_nats",
                  "geom_mean_rmse_nats", "max_suite_rmse_nats", *low.PATTERNS]
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for rank, row in enumerate(payload["low_dim_leaderboard"], 1):
            writer.writerow({"rank": rank, **row, **row["suite_rmse_nats"]})

    print(
        f"[OK] Wrote {SITE_OUT.relative_to(ROOT)} and public CSV/JSON "
        f"({payload['meta']['method_count']} methods, "
        f"{payload['meta']['total_evaluations']} evaluations)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
