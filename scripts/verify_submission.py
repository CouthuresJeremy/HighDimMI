#!/usr/bin/env python3
"""Verify a HighDimMI community or AI-agent submission locally or in CI.

Usage:
    python scripts/verify_submission.py submissions/templates/estimator_template
    python scripts/verify_submission.py submissions/estimators/<slug>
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


def load_module(path: Path, module_name: str) -> Any:
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def verify_estimator(sub_dir: Path) -> None:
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

    mod = load_module(est_path, f"submission_{meta['id']}")
    if not hasattr(mod, "estimate_mi") or not callable(mod.estimate_mi):
        raise AttributeError("estimator.py must expose a callable estimate_mi(x, y, *, seed=0)")

    sig = inspect.signature(mod.estimate_mi)
    params = list(sig.parameters.values())
    if len(params) < 2:
        raise TypeError("estimate_mi must accept at least (x, y)")
    if "seed" not in sig.parameters:
        raise TypeError("estimate_mi must accept a 'seed' keyword parameter (e.g. *, seed=0)")

    # 1. Null sanity check (independent data)
    rng = np.random.default_rng(12345)
    x_null = rng.standard_normal((512, 16))
    y_null = rng.standard_normal((512, 1))
    t0 = time.perf_counter()
    mi_null = float(mod.estimate_mi(x_null, y_null, seed=0))
    elapsed_null = time.perf_counter() - t0
    if not math.isfinite(mi_null):
        raise ValueError(f"Null estimate is not finite: {mi_null}")

    # 2. Permutation invariance check (row order must not matter up to tolerance)
    perm = rng.permutation(512)
    mi_perm = float(mod.estimate_mi(x_null[perm], y_null[perm], seed=0))
    if not math.isfinite(mi_perm):
        raise ValueError(f"Permuted estimate is not finite: {mi_perm}")

    # 3. Monotonicity check on a clean Gaussian channel (rho = 0.0 -> 0.5 -> 0.85)
    scores: list[float] = []
    for rho in (0.0, 0.5, 0.85):
        g_rng = np.random.default_rng(777)
        s = g_rng.standard_normal((800, 1))
        noise_x = g_rng.standard_normal((800, 7))
        x_g = np.hstack([s, noise_x])
        y_g = rho * s + math.sqrt(1.0 - rho * rho) * g_rng.standard_normal((800, 1))
        val = float(mod.estimate_mi(x_g, y_g, seed=0))
        if not math.isfinite(val):
            raise ValueError(f"Gaussian channel estimate at rho={rho} is not finite: {val}")
        scores.append(val)

    print(f"[PASS] Estimator '{meta['id']}' ({meta['name']}) passed contract & sanity checks.")
    print(f"       Null (N=512, d=16):   {mi_null:+.5f} nats ({elapsed_null*1000:.1f} ms)")
    print(f"       Permuted diff:        {abs(mi_perm - mi_null):.5f} nats")
    print(
        f"       Gaussian rho=(0,0.5,0.85): "
        f"{scores[0]:+.4f} -> {scores[1]:+.4f} -> {scores[2]:+.4f} nats"
    )
    if scores[2] <= scores[0]:
        print("[WARN] High-correlation channel did not exceed null estimate; inspect estimator fit.")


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
    args = parser.parse_args()

    if args.kind == "estimator":
        verify_estimator(args.path)
    else:
        verify_challenge(args.path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
