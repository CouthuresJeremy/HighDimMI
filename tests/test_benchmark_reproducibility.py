import csv
import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

from highdimmi.__main__ import main
from highdimmi._benchmark_data import dataset_rows
from highdimmi.benchmark_manifest import published_datasets, verify_manifest
from highdimmi.benchmark_reporting import (
    _signed_relative_error_pct,
    summarize_replicates,
)
from highdimmi.model_benchmarks import run_model_benchmarks
from highdimmi.scalar_benchmarks import run_scalar_benchmarks


class BenchmarkReproducibilityTests(unittest.TestCase):
    def test_signed_relative_error_preserves_direction_and_handles_zero_truth(self):
        self.assertAlmostEqual(
            _signed_relative_error_pct({"true_mi_nats": 0.4, "bias_nats": -0.5}), -125
        )
        self.assertAlmostEqual(
            _signed_relative_error_pct({"true_mi_nats": 0.2, "bias_nats": 0.05}), 25
        )
        self.assertIsNone(
            _signed_relative_error_pct({"true_mi_nats": 0.0, "bias_nats": 0.05})
        )

    def test_hash_covers_order_and_payload_with_canonical_layout(self):
        x = np.arange(24, dtype=np.int64).reshape(8, 3)
        y = np.arange(8, dtype=np.float64)

        def digest(a, b):
            return next(dataset_rows(a, {"example": (b, 0)}, replicate=0, seed=41))[
                "dataset_sha256"
            ]

        self.assertEqual(
            digest(x, y), digest(np.asfortranarray(x.astype(">i8")), y.astype(">f8"))
        )
        self.assertNotEqual(digest(x, y), digest(x, y[::-1]))
        self.assertNotEqual(digest(x, y), digest(x[::-1], y[::-1]))
        self.assertNotEqual(digest(x, y), digest(x, y.reshape(-1, 1)))

    def test_scalar_and_fitted_benchmarks_share_fingerprints(self):
        cases = ("independent", "dense-gaussian", "sparse-nonlinear", "scale-only")
        options = dict(repeats=1, seed=41, cases=cases, datasets_only=True)
        self.assertEqual(
            list(run_scalar_benchmarks(50, 16, **options)),
            list(run_model_benchmarks(50, 16, **options)),
        )

    def test_cli_checks_manifest_before_fitting(self):
        args = [
            "benchmark-scalar",
            "--samples",
            "16",
            "--features",
            "3",
            "--repeats",
            "1",
            "--methods",
            "copula",
            "--cases",
            "independent",
        ]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "datasets.csv"
            with redirect_stdout(io.StringIO()) as output:
                main([*args, "--datasets-only"])
            manifest = output.getvalue()
            path.write_text(manifest, encoding="utf-8")
            with (
                redirect_stdout(io.StringIO()) as result,
                redirect_stderr(io.StringIO()),
            ):
                main([*args, "--verify-datasets", str(path)])
            self.assertEqual(
                next(csv.DictReader(io.StringIO(result.getvalue())))["method"], "copula"
            )
            row = next(csv.DictReader(io.StringIO(manifest)))
            digest, sketch = row["dataset_sha256"], row["dataset_sketch"]
            other_sketch = " ".join(["1", *sketch.split()[1:]])
            path.write_text(
                manifest.replace(digest, "0" * len(digest)).replace(
                    sketch, other_sketch
                ),
                encoding="utf-8",
            )
            with (
                patch("highdimmi.scalar_benchmarks._compare_scalar_outcomes") as fit,
                redirect_stderr(io.StringIO()) as errors,
                self.assertRaises(SystemExit),
            ):
                main([*args, "--verify-datasets", str(path)])
            fit.assert_not_called()
            self.assertIn("SHA-256 mismatch", errors.getvalue())

    def test_sketch_accepts_rounding_and_rejects_changed_data(self):
        rng = np.random.default_rng(3)
        x, y = rng.standard_normal((2_000, 64)), rng.standard_normal(2_000)

        def matches(a, b, **reference):
            def rows(a, b):
                return [
                    {"suite": "s", **row}
                    for row in dataset_rows(a, {"c": (b, 0)}, replicate=0, seed=1)
                ]

            expected = [{**row, **reference} for row in rows(x, y)]
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "manifest.csv"
                with open(path, "w", newline="", encoding="utf-8") as file:
                    writer = csv.DictWriter(file, expected[0].keys())
                    writer.writeheader()
                    writer.writerows(expected)
                return dict(verify_manifest(path, rows(a, b)))

        self.assertEqual(matches(x, y), {"exact": 1, "numerical": 0})
        self.assertEqual(
            matches(np.nextafter(x, 9), y * (1 + 1e-10)), {"exact": 0, "numerical": 1}
        )
        one_value = x.copy()
        one_value[7, 5] += 0.001
        for a, b in (
            (one_value, y),
            (x[::-1], y[::-1]),
            (x, y[::-1]),
            (x[:, ::-1], y),
            (x, y[:, None]),
            (x, y * 1.00001),
        ):
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                matches(a, b)
        # Manifests written before sketches existed still require the exact digest.
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            matches(np.nextafter(x, 9), y, dataset_sketch="")

    def test_published_small_suite_matches_the_manifest(self):
        source = Path(__file__).resolve().parents[1] / "benchmarks/dataset-manifest.csv"
        matches = verify_manifest(
            source, published_datasets(["benchmark"]), allow_subset=True
        )
        self.assertEqual(matches.total(), 144)

    def test_label_mixture_summary_matches_published_values(self):
        source = Path(__file__).resolve().parents[1] / "benchmarks/fitted-models.csv"
        rows = list(summarize_replicates(source))
        self.assertEqual(len(rows), 144)
        result = next(
            row
            for row in rows
            if row["case"] == "label-mixture" and row["method"] == "partitioned-copula"
        )
        self.assertAlmostEqual(result["mean_mi_nats"], 0.927031295524809)
        self.assertAlmostEqual(result["rmse_nats"], 0.018903056729388974)
        relative = list(summarize_replicates(source, relative_error=True))
        self.assertIsNone(relative[0]["signed_relative_error_pct"])
        relative_result = next(
            row
            for row in relative
            if row["case"] == "label-mixture" and row["method"] == "partitioned-copula"
        )
        self.assertAlmostEqual(
            relative_result["signed_relative_error_pct"], -1.8723589549, places=5
        )
