import csv
import io
import unittest
from contextlib import redirect_stdout

import numpy as np
from threadpoolctl import threadpool_limits

from highdimmi import gaussian_flow_mi, gaussian_mi, partition_model_mi, student_t_mi
from highdimmi.__main__ import main
from highdimmi.model_benchmarks import MODEL_METHODS, _label_truth, _model_samples
from highdimmi.noise_benchmarks import _t_entropy


class FittedModelTests(unittest.TestCase):
    def test_partition_mi_combines_labels_and_local_canonical_correlations(self):
        weights = np.array([[0.4, 0.1], [0.1, 0.4]])
        cross = np.broadcast_to(np.diag([0.3, -0.75]), (2, 2, 2, 2))
        local = -0.5 * np.log1p(-np.square([0.3, 0.75])).sum()
        self.assertAlmostEqual(
            partition_model_mi(weights, cross), _label_truth(2, 0.6) + local
        )
        self.assertAlmostEqual(partition_model_mi(np.diag([0.5, 0.5])), np.log(2))
        tiny = 1e-250
        self.assertAlmostEqual(
            partition_model_mi(np.diag([1, tiny])) / tiny, -np.log(tiny)
        )
        with self.assertRaisesRegex(ValueError, "singular values"):
            partition_model_mi(weights, np.ones((2, 2)))

    def test_student_t_correction_survives_zero_latent_correlation(self):
        rng = np.random.default_rng(108)
        n = 16_000
        radial = np.sqrt(3 / rng.chisquare(3, n))[:, None]
        x = rng.standard_normal((n, 3)) * radial
        y = rng.standard_normal((n, 1)) * radial
        truth = _t_entropy(3, 3) + _t_entropy(1, 3) - _t_entropy(4, 3)
        self.assertAlmostEqual(student_t_mi(x, y, df=3), truth, delta=0.01)
        self.assertLess(gaussian_mi(x, y), truth / 2)

    def test_separate_flow_recovers_within_block_invertible_shear(self):
        x, y, truth = _model_samples(12_000, 4, "separate-shear", 41, 0)
        self.assertAlmostEqual(gaussian_flow_mi(x, y), truth, delta=0.04)
        self.assertLess(gaussian_mi(x, y), truth - 0.2)

    def test_rare_reference_and_control_are_finite(self):
        x, y, rare = _model_samples(120, 4, "rare-labels", 41, 0)
        self.assertAlmostEqual(rare, 0.0592, places=4)
        self.assertEqual(x.shape, (120, 4))
        self.assertTrue(np.all((0 <= y) & (y < 1)))
        self.assertEqual(_label_truth(100_000, 0), 0)

    def test_all_methods_available_from_benchmark_cli(self):
        with threadpool_limits(limits=1), redirect_stdout(io.StringIO()) as output:
            main(
                [
                    "benchmark-models",
                    "--samples",
                    "256",
                    "--features",
                    "6",
                    "--repeats",
                    "1",
                    "--threads",
                    "1",
                    "--ksg-backend",
                    "scipy",
                    "--cases",
                    "local-copulas",
                ]
            )
        rows = list(csv.DictReader(io.StringIO(output.getvalue())))
        self.assertEqual(tuple(row["method"] for row in rows), MODEL_METHODS)
        for row in rows:
            self.assertTrue(np.isfinite(float(row["mi_nats"])))
            self.assertAlmostEqual(
                float(row["error_nats"]),
                float(row["mi_nats"]) - float(row["true_mi_nats"]),
            )


if __name__ == "__main__":
    unittest.main()
