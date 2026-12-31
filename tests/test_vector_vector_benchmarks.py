"""Unit tests for the exact-MI vector-vector (d_y > 1) benchmark suite."""

import math
import unittest

import numpy as np

from highdimmi.estimators import ksg_mi
from highdimmi.vector_vector_benchmarks import (
    VECTOR_CASES,
    VECTOR_METHODS,
    _concept_subspace_sample,
    _nonlinear_bijection_sample,
    _shared_student_t_sample,
    _shared_vector_outcomes,
    run_vector_vector_benchmarks,
)


class VectorVectorBenchmarksTest(unittest.TestCase):
    def test_exact_truth_values_and_shapes(self):
        n, dx, dy = 128, 32, 8
        x = np.random.default_rng(0).standard_normal((n, dx))
        shared_cases = (
            "independent",
            "low-rank-gaussian",
            "multi-channel-nongaussian",
            "vector-parity-4",
            "high-mi-subspace",
        )
        outcomes = _shared_vector_outcomes(x, dy, shared_cases, seed=73, replicate=0)
        for case in shared_cases:
            y, truth = outcomes[case]
            self.assertEqual(y.shape, (n, dy))
            self.assertTrue(np.all(np.isfinite(y)))
            self.assertTrue(math.isfinite(truth))

        self.assertEqual(outcomes["independent"][1], 0.0)
        expected_low_rank = -2.0 * math.log(1.0 - 0.7**2)
        self.assertAlmostEqual(outcomes["low-rank-gaussian"][1], expected_low_rank, places=12)
        self.assertAlmostEqual(outcomes["high-mi-subspace"][1], 4.0, places=12)

        x_b, y_b, t_b = _nonlinear_bijection_sample(n, dx, dy, seed=73, replicate=0)
        self.assertEqual(x_b.shape, (n, dx))
        self.assertEqual(y_b.shape, (n, dy))
        self.assertAlmostEqual(t_b, expected_low_rank, places=12)

        x_c, y_c, t_c = _concept_subspace_sample(n, dx, dy, seed=73, replicate=0)
        self.assertEqual(x_c.shape, (n, dx))
        self.assertEqual(y_c.shape, (n, dy))
        self.assertAlmostEqual(t_c, 2.0, places=12)

        x_t, y_t, t_t = _shared_student_t_sample(n, dx, dy, seed=73, replicate=0)
        self.assertEqual(x_t.shape, (n, dx))
        self.assertEqual(y_t.shape, (n, dy))
        self.assertGreater(t_t, -2.0 * math.log(1.0 - 0.6**2))

    def test_shared_ksg_vector_matches_scipy(self):
        try:
            from highdimmi.estimators.ksg._shared import shared_ksg_vector_scores
        except ImportError:
            self.skipTest("numba not installed")

        rng = np.random.default_rng(7)
        x = rng.standard_normal((120, 12))
        y1 = rng.standard_normal((120, 4))
        y2 = np.column_stack((0.7 * x[:, :2] + 0.7 * rng.standard_normal((120, 2)), rng.standard_normal((120, 2))))
        fast = shared_ksg_vector_scores(x, [y1, y2], k=3, workers=2)
        ref1 = ksg_mi(x, y1, k=3, workers=1)
        ref2 = ksg_mi(x, y2, k=3, workers=1)
        self.assertAlmostEqual(float(fast[0]), ref1, places=11)
        self.assertAlmostEqual(float(fast[1]), ref2, places=11)

    def test_all_vector_methods_run_cleanly(self):
        rows = list(
            run_vector_vector_benchmarks(
                n=64,
                x_width=16,
                y_width=8,
                repeats=1,
                seed=73,
                folds=2,
                threads=2,
                methods=VECTOR_METHODS,
                cases=VECTOR_CASES,
            )
        )
        self.assertEqual(len(rows), len(VECTOR_METHODS) * len(VECTOR_CASES))
        for row in rows:
            self.assertEqual(row["x_features"], 16)
            self.assertEqual(row["y_features"], 8)
            self.assertTrue(math.isfinite(row["mi_nats"]))
            self.assertAlmostEqual(
                row["mi_nats"] - row["true_mi_nats"], row["error_nats"], places=12
            )

    def test_datasets_only_and_scalar_method_rejection(self):
        ds = list(
            run_vector_vector_benchmarks(
                n=64,
                x_width=16,
                y_width=8,
                repeats=1,
                seed=73,
                cases=VECTOR_CASES,
                datasets_only=True,
            )
        )
        self.assertEqual(len(ds), len(VECTOR_CASES))
        self.assertTrue(all(len(row["dataset_sha256"]) == 64 for row in ds))
        self.assertTrue(all(row["y_features"] == 8 for row in ds))

        with self.assertRaises(ValueError):
            list(
                run_vector_vector_benchmarks(
                    n=64, x_width=16, y_width=8, repeats=1, methods=("flexcode",)
                )
            )


if __name__ == "__main__":
    unittest.main()
