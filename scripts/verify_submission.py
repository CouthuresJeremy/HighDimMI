#!/usr/bin/env python3
"""Verify a HighDimMI community or AI-agent submission locally or in CI.

Usage:
    python scripts/verify_submission.py submissions/templates/estimator_template
    python scripts/verify_submission.py submissions/estimators/<slug>
    python scripts/verify_submission.py submissions/estimators/<slug> --quick
    python scripts/verify_submission.py submissions/challenges/<slug> --kind challenge
"""

from __future__ import annotations

import argparse
import importlib.util
import inspect
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src"), str(Path(__file__).resolve().parent)]
from rankings import selected_rankings  # noqa: E402

REQUIRED_ESTIMATOR_META = {
    "id",
    "name",
    "author",
    "family",
    "summary",
    "assumptions",
    "supported_shapes",
    "status",
    "version",
}

REQUIRED_CHALLENGE_META = {
    "id",
    "name",
    "author",
    "family",
    "summary",
    "challenge",
    "truth_method",
    "status",
}

ALLOWED_STATUSES = {"pending", "verified", "verified_archived", "rejected"}
CHALLENGE_KINDS = {"continuous", "discrete-categorical", "discrete-ordinal", "mixed"}

# Limits in nats. Of the 16 published methods, all but histogram and MINE stay below
# 0.052 on continuous nulls, and all stay below 0.033 when rows are reordered.
NULL_LIMIT = 0.1
PERMUTATION_LIMIT = 0.1
SIGNAL_MARGIN = 0.02
TIED_NULL_LIMIT = 0.25
SCALE_SHAPE = (20_000, 1024)


def load_module(path: Path, module_name: str) -> Any:
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def verify_estimator(sub_dir: Path, *, quick: bool = False) -> None:
    meta_path = sub_dir / "metadata.json"
    est_path = sub_dir / "estimator.py"
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing {meta_path}")
    if not est_path.exists():
        raise FileNotFoundError(f"Missing {est_path}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    missing = REQUIRED_ESTIMATOR_META - set(meta.keys())
    if missing:
        raise ValueError(f"metadata.json missing required fields: {sorted(missing)}")
    if meta["status"] not in ALLOWED_STATUSES:
        raise ValueError(f"Invalid status '{meta['status']}'; expected one of {ALLOWED_STATUSES}")

    rankings = selected_rankings(meta)
    if "rankings" in meta and (sub_dir / "results.csv").exists():
        from build_site_data import official_rows, verify_results

        verify_results(sub_dir, meta, official_rows())
    if "vector-scalar" in rankings:
        width = 1
    elif "vector-low-dim" in rankings:
        width = 4
    else:
        width = 16
    mod = load_module(est_path, f"submission_{meta['id']}")
    if not hasattr(mod, "estimate_mi") or not callable(mod.estimate_mi):
        raise AttributeError("estimator.py must expose a callable estimate_mi(x, y, *, seed=0)")

    sig = inspect.signature(mod.estimate_mi)
    params = list(sig.parameters.values())
    if len(params) < 2:
        raise TypeError("estimate_mi must accept at least (x, y)")
    if "seed" not in sig.parameters:
        raise TypeError("estimate_mi must accept a 'seed' keyword parameter (e.g. *, seed=0)")

    def estimate(x: np.ndarray, y: np.ndarray) -> float:
        # Copies keep an estimator that edits its inputs from affecting later checks.
        value = float(mod.estimate_mi(x.copy(), y.copy(), seed=0))
        if not math.isfinite(value):
            raise ValueError(f"Estimate is not finite: {value}")
        return value

    # A method with a known null bias must declare it, so reviewers can see it.
    declared = meta.get("known_null_bias_nats")
    declared = 0.0 if declared is None else declared
    if (
        isinstance(declared, bool)
        or not isinstance(declared, (int, float))
        or not (math.isfinite(declared) and declared >= 0)
    ):
        raise ValueError(
            f"known_null_bias_nats must be a finite number >= 0 or null, got {declared!r}"
        )
    null_limit = max(NULL_LIMIT, declared)

    def check_null(label: str, value: float, limit: float = null_limit) -> None:
        if abs(value) > limit:
            raise ValueError(
                f"{label}: estimated {value:+.4f} nats on independent data "
                f"(limit {limit:g}). If this bias is a documented property of the "
                f"method, set known_null_bias_nats in metadata.json."
            )

    # 1. Independent data
    rng = np.random.default_rng(12345)
    x_null = rng.standard_normal((512, 16))
    y_null = rng.standard_normal((512, width))
    mi_null = estimate(x_null, y_null)
    check_null("Null check (N=512, d=16)", mi_null)

    # 2. A strong Gaussian channel must score above none. The draws are shared.
    g_rng = np.random.default_rng(777)
    x_g = g_rng.standard_normal((800, 8))
    noise = g_rng.standard_normal((800, width))
    channels = {
        rho: np.column_stack((
            rho * x_g[:, :1] + math.sqrt(1.0 - rho * rho) * noise[:, :1],
            noise[:, 1:],
        ))
        for rho in (0.0, 0.5, 0.85)
    }
    scores = [estimate(x_g, y_g) for y_g in channels.values()]
    if not scores[2] - scores[0] > SIGNAL_MARGIN:
        raise ValueError(
            f"A strong Gaussian channel (true MI 0.64 nats) must score more than "
            f"{SIGNAL_MARGIN:g} nats above an independent one; got {scores[2]:+.4f} "
            f"and {scores[0]:+.4f}"
        )

    # 3. Row order must not matter, beyond the effect of reshuffled folds
    perm_diff = 0.0
    for x, y, value in ((x_null, y_null, mi_null), (x_g, channels[0.85], scores[2])):
        perm = rng.permutation(len(x))
        perm_diff = max(perm_diff, abs(estimate(x[perm], y[perm]) - value))
    if perm_diff > PERMUTATION_LIMIT:
        raise ValueError(
            f"Reordering the rows changed an estimate by {perm_diff:.4f} nats "
            f"(limit {PERMUTATION_LIMIT:g})"
        )

    # 4. Tied outcomes: reject them with ValueError, or stay within what Y allows.
    # Each case is judged alone, so refusing one cannot excuse a bad score on the other.
    tied_reports = []
    tied_cases = ()
    if width == 1:
        tied_null = rng.integers(0, 3, (800, 1)).astype(float)
        tied_signal = np.digitize(channels[0.85], (-0.43, 0.43)).astype(float)
        tied_cases = (("independent", tied_null), ("dependent", tied_signal))
    for label, y_tied in tied_cases:
        try:
            mi_tied = float(mod.estimate_mi(x_g.copy(), y_tied.copy(), seed=0))
        except ValueError as error:
            tied_reports.append(f"{label} rejected with ValueError ({error})")
            continue
        if not math.isfinite(mi_tied):
            raise ValueError(f"Three-level Y ({label}): estimate is not finite: {mi_tied}")
        if label == "independent":
            check_null("Three-level Y", mi_tied, max(TIED_NULL_LIMIT, declared))
        elif mi_tied > math.log(3) + 0.05:
            raise ValueError(
                f"Three-level Y: estimated {mi_tied:+.4f} nats, above its maximum "
                f"possible MI of ln 3 = {math.log(3):.4f}"
            )
        tied_reports.append(f"{label} {mi_tied:+.4f}")

    # 5. Independent data at the benchmark's own size, where overfitting can appear
    # that the small check misses
    scale_report = "SKIPPED (--quick); required before submitting"
    if not quick:
        x_wide = rng.standard_normal(SCALE_SHAPE)
        y_wide = rng.standard_normal((SCALE_SHAPE[0], width))
        t0 = time.perf_counter()
        mi_wide = estimate(x_wide, y_wide)
        check_null(f"Null check (N={SCALE_SHAPE[0]}, d={SCALE_SHAPE[1]})", mi_wide)
        scale_report = f"{mi_wide:+.5f} nats ({time.perf_counter() - t0:.1f} s)"

    print(f"[PASS] Estimator '{meta['id']}' ({meta['name']}) passed contract & sanity checks.")
    print(f"       Null (N=512, d=16):   {mi_null:+.5f} nats")
    print(f"       Null (N={SCALE_SHAPE[0]}, d={SCALE_SHAPE[1]}): {scale_report}")
    print(f"       Row order:            {perm_diff:.5f} nats maximum change")
    print(
        f"       Gaussian rho=(0,0.5,0.85): "
        f"{scores[0]:+.4f} -> {scores[1]:+.4f} -> {scores[2]:+.4f} nats"
    )
    if tied_reports:
        print(f"       Three-level Y:        {'; '.join(tied_reports)}")
    if not scores[0] < scores[1] < scores[2]:
        print("[WARN] The medium Gaussian channel did not score between the other two.")
    if declared > NULL_LIMIT:
        print(f"[WARN] Metadata declares a null bias of up to {declared:g} nats.")


def verify_challenge(sub_dir: Path) -> None:
    meta_path = sub_dir / "metadata.json"
    gen_path = sub_dir / "generator.py"
    proof_path = sub_dir / "truth_derivation.md"
    for p in (meta_path, gen_path, proof_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing {p}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    missing = REQUIRED_CHALLENGE_META - set(meta.keys())
    if missing:
        raise ValueError(f"metadata.json missing required fields: {sorted(missing)}")

    for field in ("x_kind", "y_kind"):
        if field in meta and (
            not isinstance(meta[field], str) or meta[field] not in CHALLENGE_KINDS
        ):
            raise ValueError(f"{field} must be one of {sorted(CHALLENGE_KINDS)}")

    mod = load_module(gen_path, f"challenge_{meta['id']}")
    if not hasattr(mod, "generate") or not callable(mod.generate):
        raise AttributeError("generator.py must expose generate(n_samples, d_x, d_y, seed)")

    x1, y1, mi1 = mod.generate(n_samples=256, d_x=16, d_y=1, seed=41)
    x2, y2, mi2 = mod.generate(n_samples=256, d_x=16, d_y=1, seed=41)

    if x1.shape != (256, 16) or y1.shape != (256, 1):
        raise ValueError(f"Unexpected shapes: x={x1.shape}, y={y1.shape}")
    if not (np.all(np.isfinite(x1)) and np.all(np.isfinite(y1))):
        raise ValueError("Generator returned non-finite observations")
    if not (math.isfinite(float(mi1)) and float(mi1) >= 0.0):
        raise ValueError(f"Invalid ground-truth MI: {mi1}")
    if not (np.array_equal(x1, x2) and np.array_equal(y1, y2) and mi1 == mi2):
        raise ValueError("Generator is not deterministic for a fixed seed")

    # The website displays this optional value, so it must match the generator.
    stated = meta.get("true_mi_nats")
    if stated is not None:
        full_width = float(mod.generate(n_samples=16, d_x=1024, d_y=1, seed=41)[2])
        if not math.isclose(float(stated), full_width, rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError(
                f"metadata.json true_mi_nats {stated} differs from the generator's "
                f"{full_width} at d_x = 1024"
            )

    print(
        f"[PASS] Challenge '{meta['id']}' ({meta['name']}) passed determinism & shape checks "
        f"(true MI = {float(mi1):.6f} nats)."
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify a HighDimMI submission.")
    parser.add_argument("path", type=Path, help="Path to submission directory.")
    parser.add_argument(
        "--kind",
        choices=("estimator", "challenge"),
        default="estimator",
        help="Submission type.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Skip the full-size null check while developing an estimator.",
    )
    args = parser.parse_args()

    if args.kind == "estimator":
        verify_estimator(args.path, quick=args.quick)
    else:
        verify_challenge(args.path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
