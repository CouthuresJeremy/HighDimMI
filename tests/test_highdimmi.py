import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from scipy.special import digamma, ndtri
from scipy.stats import rankdata

from highdimmi import (
    discrete_mi,
    gaussian_copula_mi,
    ksg_mi,
    screened_copula_mi,
    shannon_mi,
)
from highdimmi.__main__ import main
from highdimmi.benchmarks import run_benchmarks


class EstimatorTests(unittest.TestCase):
    def test_gaussian_reference_and_rank_invariance(self):
        rng = np.random.default_rng(42)
        x, noise = rng.normal(size=(2, 4000))
        y = 0.7 * x + np.sqrt(1 - 0.7**2) * noise
        truth = -0.5 * np.log1p(-(0.7**2))
        estimate = gaussian_copula_mi(x, y)
        self.assertAlmostEqual(estimate, truth, delta=0.04)
        self.assertAlmostEqual(
            gaussian_copula_mi(np.exp(x), np.column_stack((-y, y * 0))), estimate
        )
        self.assertAlmostEqual(ksg_mi(np.exp(x), -y), ksg_mi(x, y))

    def test_copula_handles_singular_samples_and_constants(self):
        rng = np.random.default_rng(2)
        x, y = rng.normal(size=(2, 20, 32))
        self.assertTrue(np.isfinite(gaussian_copula_mi(x, y)))
        self.assertTrue(np.isfinite(gaussian_copula_mi([0, 1], [0, 1])))
        self.assertEqual(gaussian_copula_mi(x * 0, y), 0.0)
        self.assertEqual(ksg_mi(x, y * 0), 0.0)

    def test_ksg_counts_strictly_inside_joint_radius(self):
        x = np.arange(8)
        y = np.array([4, 1, 0, 6, 3, 5, 2, 7])
        scores = ndtri((rankdata(np.column_stack((x, y)), axis=0) - 0.5) / len(x))
        distances = np.abs(scores[:, None, :] - scores[None, :, :])
        radii = np.sort(distances.max(axis=2), axis=1)[:, 3]
        counts = (distances < radii[:, None, None]).sum(axis=1)
        truth = digamma(3) + digamma(len(x)) - digamma(counts).sum(axis=1).mean()
        self.assertAlmostEqual(ksg_mi(x, y), truth)

    def test_discrete_mi_uses_whole_row_states(self):
        x = [[0, 0], [0, 1], [1, 0], [1, 1]]
        y = ["even", "odd", "odd", "even"]
        self.assertAlmostEqual(discrete_mi(x, y), np.log(2))
        self.assertAlmostEqual(discrete_mi(x, [2, 8, 8, 2]), np.log(2))
        self.assertEqual(discrete_mi([0, 0, 1, 1], y), 0.0)

    def test_direct_shannon_entropy_matches_discrete_mi(self):
        x = ["a", "a", "a", "b"]
        y = [2, 2, 5, 5]
        h_x = -0.75 * np.log(0.75) - 0.25 * np.log(0.25)
        expected = h_x + np.log(2) - 1.5 * np.log(2)
        self.assertAlmostEqual(shannon_mi(x, y), expected)
        self.assertAlmostEqual(discrete_mi(x, y), expected)
        self.assertEqual(shannon_mi([0, 0, 1, 1], [0, 1, 0, 1]), 0.0)

    def test_screened_mi_is_symmetric_and_uses_only_order(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(128, 40))
        y = rng.normal(size=(128, 48))
        y[:, 37] = 0.8 * x[:, 17] + 0.6 * y[:, 37]
        estimate = screened_copula_mi(x, y, seed=2)
        self.assertGreater(estimate, 0.25)
        self.assertAlmostEqual(screened_copula_mi(-np.exp(x), y, seed=2), estimate)
        self.assertAlmostEqual(screened_copula_mi(y, x, seed=2), estimate)
        self.assertEqual(screened_copula_mi(x * 0, y, seed=2), 0.0)
        with self.assertRaisesRegex(ValueError, "at least 8"):
            screened_copula_mi(x[:7], y[:7])

    def test_invalid_inputs(self):
        with self.assertRaisesRegex(ValueError, "same number of rows"):
            gaussian_copula_mi([0, 1, 2], [0, 1])
        with self.assertRaisesRegex(ValueError, "finite real"):
            gaussian_copula_mi([0, np.inf], [0, 1])
        with self.assertRaisesRegex(ValueError, "untied"):
            ksg_mi([0, 1, 1, 2], [0, 1, 2, 3])
        with self.assertRaisesRegex(ValueError, "integer k"):
            ksg_mi([0, 1, 2], [0, 1, 2], k=3)
        with self.assertRaisesRegex(ValueError, "non-missing"):
            discrete_mi([None, 0], [0, 1])


class WorkflowTests(unittest.TestCase):
    def test_seeded_benchmark_surfaces_nonmonotone_dependence(self):
        results = run_benchmarks([512], [1], repeats=3, seed=13)
        self.assertEqual(results, run_benchmarks([512], [1], repeats=3, seed=13))
        nonlinear = {
            row["method"]: row for row in results if row["case"] == "nonmonotone"
        }
        self.assertGreater(nonlinear["ksg"]["mean_mi_nats"], 0.2)
        self.assertLess(nonlinear["copula"]["mean_mi_nats"], 0.03)

    def test_high_dimensional_benchmark_exposes_screening_tradeoffs(self):
        results = run_benchmarks([128], [48], repeats=8, seed=41)
        comparison = {(row["case"], row["method"]): row for row in results}
        for case in ("gaussian-channel", "nonmonotone"):
            screened = comparison[case, "screened"]["rmse_nats"]
            for baseline in ("copula", "ksg"):
                self.assertLess(screened, comparison[case, baseline]["rmse_nats"])
        self.assertLess(comparison["independent", "screened"]["rmse_nats"], 0.05)
        dense = comparison["distributed-channel", "screened"]
        self.assertAlmostEqual(dense["true_mi_nats"], -0.5 * np.log1p(-(0.7**2)))
        self.assertLess(dense["mean_mi_nats"], 0.05)
        for kind in ("discrete-categorical", "discrete-ordinal"):
            discrete = {row["method"]: row for row in results if row["kind"] == kind}
            self.assertAlmostEqual(
                discrete["plugin"]["rmse_nats"], discrete["shannon"]["rmse_nats"]
            )

    def test_commands_estimate_npz_and_write_benchmark_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "paired.npz"
            np.savez(path, x=[0, 2, 0, 2], y=[1, 5, 1, 5])
            with redirect_stdout(io.StringIO()) as output:
                main(["estimate", str(path), "--kind", "discrete-ordinal"])
            self.assertAlmostEqual(json.loads(output.getvalue())["mi_nats"], np.log(2))
            with redirect_stdout(io.StringIO()) as output:
                main(
                    [
                        "estimate",
                        str(path),
                        "--kind",
                        "discrete-ordinal",
                        "--method",
                        "shannon",
                    ]
                )
            self.assertEqual(json.loads(output.getvalue())["method"], "shannon")
            self.assertAlmostEqual(json.loads(output.getvalue())["mi_nats"], np.log(2))

            x = np.arange(32)
            np.savez(path, x=x, y=x**2)
            with redirect_stdout(io.StringIO()) as output:
                main(["estimate", str(path), "--method", "screened", "--seed", "42"])
            self.assertEqual(json.loads(output.getvalue())["method"], "screened")
            self.assertGreater(json.loads(output.getvalue())["mi_nats"], 1.0)

        with redirect_stdout(io.StringIO()) as output:
            main(["benchmark", "--samples", "8", "--dimensions", "1", "--repeats", "2"])
        rows = list(csv.DictReader(io.StringIO(output.getvalue())))
        self.assertEqual(len(rows), 13)
        self.assertEqual(
            {row["kind"] for row in rows},
            {
                "continuous-ordinal",
                "discrete-ordinal",
                "discrete-categorical",
            },
        )
