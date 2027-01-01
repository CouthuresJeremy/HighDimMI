import unittest

import numpy as np
from scipy.integrate import simpson
from scipy.special import ndtri
from threadpoolctl import threadpool_limits

from highdimmi import flexcode_mi, ksg_mi, ridge_copula_mi, spline_flow_mi
from highdimmi.estimators._scalar import _empirical_quantiles, _normal_design
from highdimmi.estimators.spline_flow import _density, _spline_basis
from highdimmi.scalar_benchmarks import (
    CASES,
    MODEL_METHODS,
    run_scalar_benchmarks,
    scalar_sample,
)


class ScalarBenchmarkTests(unittest.TestCase):
    def test_training_rank_sort_handles_ties_and_heldout_tails(self):
        training = np.array([[2, 8], [0, 4], [2, 6], [1, 4], [10, 4]])
        heldout = np.array([[-1, 4], [2, 9], [3, 5]])
        train_scores, test_scores = _normal_design(training, heldout)
        for column in range(training.shape[1]):
            reference = np.sort(training[:, column])
            for rows, scores in ((training, train_scores), (heldout, test_scores)):
                expected = ndtri(_empirical_quantiles(reference, rows[:, column]))
                np.testing.assert_array_equal(
                    scores[:, column], expected.astype(np.float32)
                )

    def test_population_truths_and_scalar_shape(self):
        x, y, truth = scalar_sample(32, 1024, "dense-gaussian")
        self.assertEqual(x.shape, (32, 1024))
        self.assertEqual(y.shape, (32,))
        self.assertAlmostEqual(truth, 0.33667227663188276)
        self.assertEqual(scalar_sample(32, 1024, "independent")[2], 0)
        self.assertEqual(scalar_sample(32, 1024, "sparse-nonlinear")[2], truth)
        self.assertAlmostEqual(
            scalar_sample(32, 1024, "scale-only")[2], 0.2534713551347875
        )

    def test_quadratic_spline_density_is_positive_and_normalized(self):
        grid = np.linspace(0, 1, 1001)
        basis = _spline_basis(grid)
        context = np.tile([1.0, -0.75, 0.15], (len(grid), 1))
        weights = np.random.default_rng(42).normal(size=(3, basis.shape[1]))
        density, _, _ = _density(context, basis, weights)
        self.assertTrue(np.all(density > 0))
        self.assertAlmostEqual(simpson(density, x=grid), 1.0, places=10)

    def test_new_estimators_are_order_invariant_and_accept_scalar_first(self):
        x, y, _ = scalar_sample(750, 8, "dense-gaussian")
        with threadpool_limits(limits=1):
            for method in (ridge_copula_mi, flexcode_mi, spline_flow_mi):
                estimate = method(x, y)
                self.assertGreater(estimate, 0.02)
                self.assertAlmostEqual(estimate, method(np.exp(y), np.exp(x)), places=6)
                self.assertEqual(method(x, np.ones_like(y)), 0.0)
                with self.assertRaisesRegex(ValueError, "single-column"):
                    method(x, x)

    def test_flexible_densities_refuse_repeated_outcomes(self):
        rng = np.random.default_rng(5)
        x, y = rng.normal(size=(600, 4)), rng.normal(size=600)
        one_repeat = y.copy()
        one_repeat[0] = one_repeat[1]
        for method in (flexcode_mi, spline_flow_mi):
            self.assertLess(abs(method(x, y)), 0.05)
            for tied in (rng.integers(0, 3, 600), one_repeat):
                with self.assertRaisesRegex(ValueError, "repeated"):
                    method(x, tied)
                with self.assertRaisesRegex(ValueError, "repeated"):
                    method(tied, x)

    def test_exact_shared_ksg_reproduces_the_standard_estimator(self):
        try:
            from highdimmi.estimators.ksg._shared import shared_ksg_scores
        except ImportError:
            self.skipTest("fast-benchmark extra is unavailable")
        rng = np.random.default_rng(11)
        x = rng.normal(size=(75, 40))
        ys = rng.normal(size=(75, 4))
        expected = [ksg_mi(x, y) for y in ys.T]
        np.testing.assert_allclose(
            shared_ksg_scores(x, ys, workers=2), expected, atol=1e-13
        )

    def test_benchmark_reports_each_method_and_error(self):
        rows = list(
            run_scalar_benchmarks(96, 7, repeats=1, threads=1, ksg_backend="scipy")
        )
        self.assertEqual(len(rows), len(CASES) * len(MODEL_METHODS))
        self.assertEqual({row["method"] for row in rows}, set(MODEL_METHODS))
        for row in rows:
            self.assertEqual(row["y_features"], 1)
            self.assertAlmostEqual(
                row["error_nats"], row["mi_nats"] - row["true_mi_nats"]
            )
