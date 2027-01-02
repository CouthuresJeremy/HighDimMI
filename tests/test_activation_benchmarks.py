"""Scientific and contract checks for unranked activation challenges."""

import json
import math
import unittest
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr, ndtri, xlogy
from scipy.stats import norm

from highdimmi.activation_benchmarks import (
    ACTIVATION_CASES,
    GAUSSIAN_CASES,
    binary_channel_mi,
    clipped_channel_mi,
    gaussian_channel_mi,
    generate_activation_case,
    relu_channel_mi,
)

ROOT = Path(__file__).resolve().parents[1]


def independent_relu_reference(rho, threshold):
    """Integrate both contributions directly, rather than using the formula."""
    sigma = math.sqrt(1 - rho * rho)
    p = ndtr(threshold)

    def atom(y):
        q = ndtr((threshold - rho * y) / sigma)
        return norm.pdf(y) * (xlogy(q, q) - xlogy(q, p))

    def active(s):
        # KL(N(rho*s,sigma^2)||N(0,1)).
        return norm.pdf(s) * (math.log(1 / sigma) + (sigma**2 + (rho * s)**2 - 1) / 2)

    return quad(atom, -12, 12, epsabs=1e-12)[0] + quad(active, threshold, 12, epsabs=1e-12)[0]


class ActivationBenchmarkTests(unittest.TestCase):
    def test_quadrature_against_independent_reference(self):
        for rho in (0.0, 0.3, 0.7, 0.95):
            for threshold in (-2.0, 0.0, float(ndtri(0.9)), float(ndtri(0.99))):
                with self.subTest(rho=rho, threshold=threshold):
                    truth = relu_channel_mi(rho, threshold)
                    self.assertAlmostEqual(truth, independent_relu_reference(rho, threshold), places=11)
                    self.assertGreaterEqual(truth, -1e-12)
                    self.assertLessEqual(truth, gaussian_channel_mi(rho) + 1e-12)

    def test_two_sided_clipping_against_independent_reference(self):
        for rho in (0.0, 0.3, 0.7, 0.95):
            for limit in (0.5, 1.0, 2.0):
                # Clip on both sides: subtract twice the one-tail information
                # loss from the full Gaussian channel. The tails are disjoint.
                direct = 2 * independent_relu_reference(rho, -limit) - gaussian_channel_mi(rho)
                self.assertAlmostEqual(clipped_channel_mi(rho, limit), direct, places=11)
        x, y, truth = generate_activation_case("clipped-gaussian", 4096, 8)
        xr, yr, reverse = generate_activation_case("clipped-feature", 4096, 8)
        self.assertEqual(truth, reverse)
        self.assertTrue(np.all(x <= 1) and np.all(x >= -1))
        self.assertGreater(np.mean(x == 1), 0.1)
        self.assertGreater(np.mean(x == -1), 0.1)
        np.testing.assert_array_equal(yr, np.clip(y, -1, 1))
        self.assertTrue(np.all(xr > 0))

    def test_censoring_and_binary_bounds(self):
        for rho in (0.3, 0.7, 0.95):
            truths = [relu_channel_mi(rho, b) for b in (-2, 0, 1, 2, 3)]
            self.assertTrue(all(a > b for a, b in zip(truths, truths[1:])))
        _, _, binary = generate_activation_case("binary-activation-gaussian", 16, 8)
        self.assertAlmostEqual(binary, 0.18836855200731287, places=12)
        self.assertLess(binary, relu_channel_mi(0.7, 0))
        self.assertEqual(relu_channel_mi(0, 0), 0.0)

    def test_all_cases_shapes_reproducibility_and_metadata(self):
        for case in ACTIVATION_CASES:
            with self.subTest(case=case):
                x, y, truth = generate_activation_case(case, 128, 17, seed=3)
                xx, yy, tt = generate_activation_case(case, 128, 17, seed=3)
                self.assertEqual(x.shape, (128, 17))
                self.assertEqual(y.shape, (128, 1))
                self.assertTrue(np.isfinite(x).all() and np.isfinite(y).all())
                self.assertTrue(math.isfinite(truth) and truth >= 0)
                np.testing.assert_array_equal(x, xx)
                np.testing.assert_array_equal(y, yy)
                self.assertEqual(truth, tt)
                # Truth cannot depend on sample count or seed.
                _, _, other_truth = generate_activation_case(case, 16, 1024, seed=91)
                self.assertEqual(truth, other_truth)
                meta = json.loads(
                    (ROOT / "submissions" / "challenges" / case / "metadata.json").read_text(
                        encoding="utf-8"
                    )
                )
                self.assertEqual(meta["id"], case)
                self.assertAlmostEqual(meta["true_mi_nats"], truth, places=12)
                if meta["x_kind"].startswith("discrete-"):
                    self.assertTrue(np.issubdtype(x.dtype, np.integer))
                if meta["y_kind"] == "discrete-categorical":
                    self.assertTrue(np.issubdtype(y.dtype, np.integer))
                    self.assertTrue(set(y.ravel()).issubset({3, 17, 41, 82}))

    def test_paired_sparsity_and_null_controls(self):
        cases = ("relu-gaussian", "relu-sparse", "relu-rare", "relu-null")
        generated = [generate_activation_case(c, 4096, 16, seed=8) for c in cases]
        for case, (x, _, truth) in zip(cases, generated):
            _, zero_fraction = GAUSSIAN_CASES[case]
            self.assertAlmostEqual(np.mean(x == 0), zero_fraction, delta=0.01)
            self.assertTrue(np.all(x >= 0))
            if case == "relu-null":
                self.assertEqual(truth, 0)
        # Dependent censoring variants share underlying observations and outcome.
        for _, y, _ in generated[1:3]:
            np.testing.assert_array_equal(y, generated[0][1])
        np.testing.assert_array_equal(generated[3][0], generated[0][0])

    def test_matched_mask_outcomes_and_magnitude_truth(self):
        variants = ("relu-mask-continuous", "relu-mask-mixed", "relu-mask-categorical")
        data = [generate_activation_case(c, 2048, 8, seed=13) for c in variants]
        x0, continuous, truth = data[0]
        x1, mixed, t1 = data[1]
        x2, categorical, t2 = data[2]
        np.testing.assert_array_equal(x0, x1)
        np.testing.assert_array_equal(x0, x2)
        np.testing.assert_array_equal(continuous >= 0.5, mixed > 0)
        np.testing.assert_array_equal(continuous >= 0.5, categorical == 17)
        self.assertEqual(truth, binary_channel_mi(0.05))
        self.assertEqual(t1, truth)
        self.assertEqual(t2, truth)
        xn, yn, tn = generate_activation_case("relu-mask-categorical-null", 2048, 8, seed=13)
        np.testing.assert_array_equal(xn, x0)
        self.assertEqual(tn, 0)
        self.assertTrue(set(yn.ravel()).issubset({3, 17}))
        xm, _, tm = generate_activation_case("relu-magnitude-only", 4096, 8, seed=13)
        self.assertAlmostEqual(np.mean(xm == 0), 0.75, delta=0.01)
        self.assertAlmostEqual(tm, 0.25 * gaussian_channel_mi(0.7), places=14)

    def test_recoverable_pairs_and_multilayer_geometry(self):
        seed, width = 23, 33
        permutation = np.random.default_rng([seed, 103]).permutation(width)
        undo = np.argsort(permutation)
        x, y, truth = generate_activation_case("relu-paired", 256, width, seed=seed)
        original = np.random.default_rng([seed, 101]).standard_normal((256, width))
        pair = x[:, undo[:2]]
        np.testing.assert_array_equal(pair[:, 0] - pair[:, 1], original[:, 0])
        self.assertEqual(truth, gaussian_channel_mi(0.7))
        _, base_y, _ = generate_activation_case("relu-gaussian", 256, width, seed=seed)
        np.testing.assert_array_equal(y, base_y)

        x, _, truth = generate_activation_case("multilayer-low-rank", 256, width, seed=seed)
        signed = x[:, undo]
        half = width // 2
        recovered_projection = signed[:, :half] - signed[:, half:2 * half]
        self.assertEqual(np.linalg.matrix_rank(recovered_projection), 4)
        self.assertTrue(np.all(signed >= 0))
        np.testing.assert_allclose(signed[:, -1], signed[:, 0], atol=1e-12)
        self.assertEqual(truth, gaussian_channel_mi(0.7))

    def test_invertible_and_multiclass_cases(self):
        seed, width, n = 41, 12, 2048
        rng = np.random.default_rng([seed, 101])
        z = rng.standard_normal((n, width))
        undo = np.argsort(np.random.default_rng([seed, 103]).permutation(width))
        x, _, truth = generate_activation_case("activation-invariance", n, width, seed=seed)
        reconstructed = np.log(np.expm1(x[:, undo]))
        even = reconstructed[:, ::2]
        reconstructed[:, ::2] = np.where(even >= 0, even, even / 0.1)
        np.testing.assert_allclose(reconstructed, z, atol=1e-13)
        self.assertEqual(truth, gaussian_channel_mi(0.7))
        _, y, multiclass_truth = generate_activation_case("continuous-categorical", n, width, seed=seed)
        self.assertEqual(set(y.ravel()), {3, 17, 41, 82})
        self.assertAlmostEqual(multiclass_truth, math.log(4) + 0.85 * math.log(0.85) + 0.15 * math.log(0.05), places=13)

    def test_invalid_shapes_and_cases(self):
        for case, width, dy in (("bad", 8, 1), ("relu-paired", 1, 1), ("relu-gaussian", 0, 1), ("relu-gaussian", 8, 2)):
            with self.subTest(case=case):
                with self.assertRaises(ValueError):
                    generate_activation_case(case, 16, width, dy)


if __name__ == "__main__":
    unittest.main()
