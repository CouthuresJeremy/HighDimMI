import unittest

import numpy as np

from highdimmi import low_dimensional_benchmarks as low


class LowDimensionalTests(unittest.TestCase):
    def test_population_mi_from_joint_covariance(self):
        for pattern in low.PATTERNS:
            for case, width, truth in low.conditions(pattern):
                with self.subTest(pattern=pattern, case=case):
                    signal, noise = low.channel(pattern, width, truth)
                    covariance = signal @ signal.T + noise @ noise.T
                    np.testing.assert_allclose(covariance, np.eye(width), atol=1e-14)
                    joint = np.block([
                        [np.eye(signal.shape[1]), signal.T],
                        [signal, covariance],
                    ])
                    sign, logdet = np.linalg.slogdet(joint)
                    self.assertEqual(sign, 1)
                    self.assertAlmostEqual(-logdet / 2, truth, places=12)
                    if pattern == "single":
                        self.assertFalse(signal[1:].any())
                    if pattern == "redundant":
                        self.assertTrue(np.all(signal > 0))
                    if pattern == "distributed":
                        self.assertEqual(np.linalg.matrix_rank(signal), width)

    def test_matched_draws_and_inverse(self):
        x = np.random.default_rng(42).standard_normal((100, 24))
        for rank in (1, 2, 4, 8):
            np.testing.assert_allclose(low.shear(low.shear(x, rank), rank, inverse=True), x, atol=1e-14)
        counts = []
        for pattern in low.PATTERNS:
            runs = list(low.datasets(pattern, n=100, x_width=24))
            counts.append(sum(len(outcomes) for _, _, outcomes in runs))
            for base, transformed in zip(runs[::2], runs[1::2]):
                self.assertEqual(base[0], transformed[0])
                self.assertFalse(np.array_equal(base[1], transformed[1]))
                for case, (y, truth) in base[2].items():
                    other, reference = transformed[2][case.replace("gaussian", "shear")]
                    np.testing.assert_array_equal(y, other)
                    self.assertEqual(reference, truth)
        self.assertEqual(counts, [12, 36, 36, 36])
