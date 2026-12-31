"""Tests for the multi-index benchmark suite."""

import math
import unittest

import numpy as np

from highdimmi.multi_index_benchmarks import (
    MULTI_INDEX_CASES,
    run_multi_index_benchmarks,
)


class MultiIndexBenchmarkTests(unittest.TestCase):
    def test_small_run_covers_all_cases_with_finite_estimates(self):
        rows = list(
            run_multi_index_benchmarks(
                n=48,
                width=12,
                repeats=1,
                seed=41,
                folds=2,
                threads=1,
                methods=("gaussian", "partitioned-copula"),
                cases=MULTI_INDEX_CASES,
            )
        )
        self.assertEqual(len(rows), len(MULTI_INDEX_CASES) * 2)
        seen_cases = {row["case"] for row in rows}
        self.assertEqual(seen_cases, set(MULTI_INDEX_CASES))
        for row in rows:
            self.assertTrue(math.isfinite(row["mi_nats"]))
            self.assertAlmostEqual(
                row["mi_nats"] - row["true_mi_nats"], row["error_nats"], places=12
            )

    def test_datasets_only_produces_deterministic_digests(self):
        first = list(
            run_multi_index_benchmarks(
                n=32, width=12, repeats=1, seed=41, datasets_only=True
            )
        )
        second = list(
            run_multi_index_benchmarks(
                n=32, width=12, repeats=1, seed=41, datasets_only=True
            )
        )
        self.assertEqual(first, second)
        self.assertEqual(len(first), len(MULTI_INDEX_CASES))


if __name__ == "__main__":
    unittest.main()
