import csv
import io
import unittest
from contextlib import redirect_stdout

import numpy as np
from scipy.special import i0, ndtr, ndtri, stdtrit
from scipy.stats import multivariate_t, t

from highdimmi.__main__ import main
from highdimmi.noise_benchmarks import (
    CASES,
    CLAYTON_THETA,
    PHASE_KAPPA,
    T_DF,
    T_RHO,
    _channel,
    _fixed_width_samples,
    _matched_samples,
    run_fixed_width_noise_benchmarks,
)
from highdimmi.scalar_benchmarks import MODEL_METHODS
from threadpoolctl import threadpool_limits


class NoiseBenchmarkTests(unittest.TestCase):
    def test_both_noise_commands_default_to_all_continuous_methods(self):
        common = [
            "--samples",
            "96",
            "--repeats",
            "1",
            "--threads",
            "1",
            "--ksg-backend",
            "scipy",
            "--cases",
            "clayton",
        ]
        commands = (
            ["benchmark-noise", "--active-features", "4", "--widths", "8"],
            ["benchmark-noise-fixed", "--features", "8", "--active-counts", "4"],
        )
        for command in commands:
            with (
                self.subTest(suite=command[0]),
                threadpool_limits(limits=1),
                redirect_stdout(io.StringIO()) as output,
            ):
                main([*command, *common])
            rows = list(csv.DictReader(io.StringIO(output.getvalue())))
            self.assertEqual(tuple(row["method"] for row in rows), MODEL_METHODS)
            self.assertTrue(all(np.isfinite(float(row["mi_nats"])) for row in rows))

    def test_padding_preserves_signal_outcomes_and_existing_noise_columns(self):
        narrow, narrow_order, narrow_outcomes = _matched_samples(80, 3, 7, CASES, 57, 0)
        wide, wide_order, wide_outcomes = _matched_samples(80, 3, 17, CASES, 57, 0)
        np.testing.assert_array_equal(narrow, wide[:, :7])
        np.testing.assert_array_equal(narrow_order, wide_order[:7])
        for case in CASES:
            np.testing.assert_array_equal(
                narrow_outcomes[case][0], wide_outcomes[case][0]
            )
            self.assertEqual(narrow_outcomes[case][1], wide_outcomes[case][1])

    def test_conditional_samplers_agree_with_closed_form_references(self):
        rng = np.random.default_rng(42)
        u = rng.random(80_000)
        y, truth = _channel(u, "student-t", rng)
        latent = stdtrit(T_DF, u)
        log_ratio = (
            multivariate_t.logpdf(
                np.column_stack((latent, y)), shape=[[1, T_RHO], [T_RHO, 1]], df=T_DF
            )
            - t.logpdf(latent, T_DF)
            - t.logpdf(y, T_DF)
        )
        self.assertAlmostEqual(log_ratio.mean(), truth, delta=0.012)

        y, truth = _channel(u, "clayton", rng)
        theta = CLAYTON_THETA
        log_ratio = (
            np.log1p(theta)
            - (1 + theta) * (np.log(u) + np.log(y))
            - (2 + 1 / theta) * np.log(u ** (-theta) + y ** (-theta) - 1)
        )
        self.assertAlmostEqual(log_ratio.mean(), truth, delta=0.012)

        y, truth = _channel(u, "wrapped-von-mises", rng)
        log_ratio = PHASE_KAPPA * np.cos(2 * np.pi * (y - u)) - np.log(i0(PHASE_KAPPA))
        self.assertAlmostEqual(log_ratio.mean(), truth, delta=0.012)

    def test_cli_reports_case_truths_and_actual_noise_fractions(self):
        with redirect_stdout(io.StringIO()) as stdout:
            main(
                [
                    "benchmark-noise",
                    "--samples",
                    "128",
                    "--active-features",
                    "4",
                    "--widths",
                    "4",
                    "8",
                    "--repeats",
                    "1",
                    "--threads",
                    "1",
                    "--methods",
                    "copula",
                    "ridge-copula",
                ]
            )
        rows = list(csv.DictReader(io.StringIO(stdout.getvalue())))
        self.assertEqual(len(rows), 16)
        for row in rows:
            expected = (
                1 if row["case"] == "independent" else 1 - 4 / int(row["x_features"])
            )
            self.assertEqual(float(row["noise_fraction"]), expected)
            self.assertAlmostEqual(
                float(row["error_nats"]),
                float(row["mi_nats"]) - float(row["true_mi_nats"]),
            )

    def test_fixed_width_keeps_predictors_and_channel_innovations_matched(self):
        case = "wrapped-von-mises"
        x, outcomes = _fixed_width_samples(80, 8, (8, 3, 1), CASES, 57, 0)
        x_single, single = _fixed_width_samples(80, 8, (3,), (case,), 57, 0)
        np.testing.assert_array_equal(x, x_single)
        np.testing.assert_array_equal(outcomes[case, 3][0], single[case, 3][0])

        support = np.random.default_rng(np.random.SeedSequence([57, 0, 1])).permutation(
            8
        )
        innovations = []
        for active in (8, 3, 1):
            u = ndtr(ndtri(x[:, support[:active]]).sum(axis=1) / np.sqrt(active))
            y, truth = outcomes[case, active]
            self.assertEqual(truth, outcomes[case, 8][1])
            innovations.append(np.exp(2j * np.pi * (y - u)))
        np.testing.assert_allclose(innovations[0], innovations[1], atol=1e-12)
        np.testing.assert_allclose(innovations[0], innovations[2], atol=1e-12)
        self.assertEqual(outcomes["independent", 0][1], 0)

    def test_fixed_width_cli_sweeps_informative_counts_and_emits_one_null(self):
        with redirect_stdout(io.StringIO()) as stdout:
            main(
                [
                    "benchmark-noise-fixed",
                    "--samples",
                    "128",
                    "--features",
                    "8",
                    "--active-counts",
                    "8",
                    "4",
                    "1",
                    "--repeats",
                    "1",
                    "--threads",
                    "1",
                    "--methods",
                    "copula",
                    "ridge-copula",
                ]
            )
        rows = list(csv.DictReader(io.StringIO(stdout.getvalue())))
        self.assertEqual(len(rows), 20)
        self.assertEqual({int(row["x_features"]) for row in rows}, {8})
        for case in CASES:
            case_rows = [row for row in rows if row["case"] == case]
            counts = {0} if case == "independent" else {1, 4, 8}
            self.assertEqual(len(case_rows), 2 * len(counts))
            self.assertEqual(
                {int(row["informative_features"]) for row in case_rows}, counts
            )
            self.assertEqual(
                {float(row["noise_fraction"]) for row in case_rows},
                {1 - count / 8 for count in counts},
            )
            self.assertEqual(len({float(row["true_mi_nats"]) for row in case_rows}), 1)

    def test_fixed_width_rejects_invalid_informative_counts(self):
        for counts in ((), (0, 3), (3, 9), (3, 3)):
            with (
                self.subTest(counts=counts),
                self.assertRaisesRegex(ValueError, "informative counts"),
            ):
                next(run_fixed_width_noise_benchmarks(128, 8, counts))
