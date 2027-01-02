"""Check submissions, their verifier, and the metadata shown on the website."""

import contextlib
import csv
import importlib.util
import io
import json
import math
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
CHALLENGES = ROOT / "submissions" / "challenges"
ESTIMATOR_TEMPLATE = ROOT / "submissions" / "templates" / "estimator_template"


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


VERIFIER = _load_script("verify_submission")
SITE_DATA = _load_script("build_site_data")
RUNNER = _load_script("run_submission")
SUMMARIZER = _load_script("summarize_submission_run")


def _verify(path):
    with contextlib.redirect_stdout(io.StringIO()):
        VERIFIER.verify_challenge(path)


class ChallengeSubmissionTests(unittest.TestCase):
    def test_submitted_challenges_pass_the_verifier(self):
        for path in sorted(p.parent for p in CHALLENGES.glob("*/metadata.json")):
            with self.subTest(challenge=path.name):
                _verify(path)

    def test_verifier_rejects_a_stated_mi_that_differs_from_the_generator(self):
        with tempfile.TemporaryDirectory() as folder:
            copy = Path(folder) / "challenge"
            shutil.copytree(ROOT / "submissions/templates/challenge_template", copy)
            _verify(copy)
            meta = json.loads((copy / "metadata.json").read_text(encoding="utf-8"))
            meta["true_mi_nats"] += 0.01
            (copy / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "true_mi_nats"):
                _verify(copy)

    def test_verifier_rejects_unknown_challenge_kind(self):
        with tempfile.TemporaryDirectory() as folder:
            copy = Path(folder) / "challenge"
            shutil.copytree(ROOT / "submissions/templates/challenge_template", copy)
            meta = json.loads((copy / "metadata.json").read_text(encoding="utf-8"))
            meta["x_kind"] = "mixed"
            meta["y_kind"] = "continuous"
            (copy / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
            _verify(copy)
            meta["y_kind"] = "unknown"
            (copy / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "y_kind"):
                _verify(copy)

    def test_site_exports_optional_distribution_kinds(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "example"
            path.mkdir()
            (path / "metadata.json").write_text(json.dumps({
                "id": "example", "status": "pending", "x_kind": "mixed",
                "y_kind": "discrete-categorical",
            }), encoding="utf-8")
            [entry] = SITE_DATA.read_challenges(Path(folder))
            self.assertEqual(entry["x_kind"], "mixed")
            self.assertEqual(entry["y_kind"], "discrete-categorical")

    def test_site_lists_folders_and_hides_rejected_challenges(self):
        with tempfile.TemporaryDirectory() as folder:
            for name, status in (("shown", "pending"), ("hidden", "rejected")):
                path = Path(folder) / name
                path.mkdir()
                (path / "metadata.json").write_text(
                    json.dumps({"id": "other-id", "status": status}), encoding="utf-8"
                )
            entries = SITE_DATA.read_challenges(Path(folder))
        self.assertEqual([entry["folder"] for entry in entries], ["shown"])
        self.assertIsNone(entries[0]["true_mi_nats"])


class EstimatorVerifierTests(unittest.TestCase):
    """Each fake below returns finite numbers, which alone must not be enough."""

    def verify(self, body, *, quick=True, **meta):
        with tempfile.TemporaryDirectory() as folder:
            copy = Path(folder) / "estimator"
            shutil.copytree(ESTIMATOR_TEMPLATE, copy)
            path = copy / "metadata.json"
            base = json.loads(path.read_text(encoding="utf-8"))
            path.write_text(json.dumps({**base, **meta}), encoding="utf-8")
            source = (copy / "estimator.py").read_text(encoding="utf-8")
            source = source.replace("def estimate_mi(", "def honest(")
            (copy / "estimator.py").write_text(
                f"{source}\n\ndef estimate_mi(x, y, *, seed=0):\n    {body}\n",
                encoding="utf-8",
            )
            with contextlib.redirect_stdout(io.StringIO()) as output:
                VERIFIER.verify_estimator(copy, quick=quick)
            return output.getvalue()

    def test_accepts_the_template_method(self):
        self.assertIn("[PASS]", self.verify("return honest(x, y)"))

    def test_vector_only_verification(self):
        body = "assert y.shape[1] == 4; return honest(x, y)"
        self.assertIn("[PASS]", self.verify(body, rankings=["vector-low-dim"]))
        for invalid in ([], ["unknown"], ["vector-scalar"] * 2, "vector-low-dim"):
            with self.assertRaisesRegex(ValueError, "rankings"):
                self.verify(body, rankings=invalid)

    def test_rejects_a_constant(self):
        with self.assertRaisesRegex(ValueError, "independent data"):
            self.verify("return 5.0")
        with self.assertRaisesRegex(ValueError, "must score more than"):
            self.verify("return 0.05")

    def test_warns_when_only_the_medium_signal_is_out_of_order(self):
        # The medium channel is the only one with a correlation near 0.5.
        body = (
            "r = abs(np.corrcoef(x[:, 0], y[:, 0])[0, 1]); "
            "return 0.0 if 0.3 < r < 0.7 else honest(x, y)"
        )
        self.assertIn("[WARN] The medium", self.verify(body))

    def test_rejects_dependence_on_row_order(self):
        with self.assertRaisesRegex(ValueError, "Reordering"):
            self.verify("return honest(x, y) * (1 + 0.5 * np.tanh(x[0, 0]))")

    def test_rejects_invented_information_from_tied_outcomes(self):
        tied = "len(np.unique(y)) < 10"
        with self.assertRaisesRegex(ValueError, "Three-level Y.*independent"):
            self.verify(f"return 0.7 if {tied} else honest(x, y)")
        with self.assertRaisesRegex(ValueError, "maximum possible"):
            self.verify(f"return honest(x, y) * (4 if {tied} else 1)")

    def test_refusing_one_tied_case_does_not_excuse_the_other(self):
        tied = "len(np.unique(y)) < 10"
        related = "abs(np.corrcoef(x[:, 0], y[:, 0])[0, 1]) > 0.5"
        for refuse, score, message in (
            (related, 0.7, "Three-level Y.*independent"),
            (f"not {related}", 4.0, "maximum possible"),
        ):
            body = (
                f"if {tied} and {refuse}: raise ValueError('ties')\n"
                f"    return {score} if {tied} else honest(x, y)"
            )
            with self.subTest(refuse=refuse), self.assertRaisesRegex(ValueError, message):
                self.verify(body)

    def test_rejects_an_invalid_declared_bias(self):
        for value in (float("nan"), float("inf"), -0.1, True, "0.6"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "known_null_bias_nats must be"):
                    self.verify("return honest(x, y)", known_null_bias_nats=value)

    def test_accepts_refusing_tied_outcomes(self):
        body = (
            "if len(np.unique(y)) < len(y): raise ValueError('ties')\n"
            "    return honest(x, y)"
        )
        self.assertIn("rejected with ValueError (ties)", self.verify(body))

    def test_full_size_null_catches_bias_absent_from_small_samples(self):
        body = "return honest(x, y) + 0.5 * (len(x) > 1000)"
        with patch.object(VERIFIER, "SCALE_SHAPE", (1_200, 8)):
            self.assertIn("SKIPPED", self.verify(body))
            with self.assertRaisesRegex(ValueError, "N=1200, d=8"):
                self.verify(body, quick=False)
            report = self.verify(body, quick=False, known_null_bias_nats=0.6)
        self.assertIn("declares a null bias of up to 0.6", report)


class SubmissionRunTests(unittest.TestCase):
    """Run the whole command on a small stand-in for the official suites."""

    def run_main(self, folder, *options):
        from highdimmi.model_benchmarks import model_datasets

        small = {
            "fitted-models": (
                "benchmark-models",
                41,
                lambda seed: model_datasets(300, 4, 2, seed, ("independent", "dense-gaussian")),
            )
        }
        argv = ["run_submission.py", str(folder), "--suites", "fitted-models", *options]
        with (
            patch.object(RUNNER, "RESULT_SUITES", small),
            patch.object(RUNNER, "verify_manifest"),
            patch("sys.argv", argv),
            contextlib.redirect_stdout(io.StringIO()) as output,
        ):
            code = RUNNER.main()
        return code, output.getvalue()

    def test_fresh_seed_exposes_memorized_draws_and_keeps_results(self):
        with tempfile.TemporaryDirectory() as folder:
            copy = Path(folder) / "estimator"
            shutil.copytree(ESTIMATOR_TEMPLATE, copy)
            # Perfect on the official draws only: recognizes seed 41 and 42.
            (copy / "estimator.py").write_text(
                "import numpy as np\n"
                "def estimate_mi(x, y, *, seed=0):\n"
                "    r = np.corrcoef(x.sum(axis=1), y[:, 0])[0, 1]\n"
                "    truth = 0.33667227663188276 if r > 0.35 else 0.0\n"
                "    return truth if seed in (41, 42) else truth + 0.5\n",
                encoding="utf-8",
            )
            self.assertEqual(self.run_main(copy)[0], 0)
            saved = (copy / "results.csv").read_bytes()
            self.assertEqual(self.run_main(copy, "--check")[0], 0)
            code, report = self.run_main(copy, "--fresh-seed", "900")
            self.assertEqual(code, 0)
            self.assertRegex(report, r"fitted-models +0\.0000 +0\.5000 +\+0\.5000")
            self.assertEqual((copy / "results.csv").read_bytes(), saved)

    def test_fresh_seed_avoids_the_official_draws(self):
        for seed in (40, 41, 42, 56, 58, 72, 74, -5):
            with self.subTest(seed=seed), self.assertRaisesRegex(ValueError, "official"):
                RUNNER.choose_fresh_seed(seed)
        self.assertEqual(RUNNER.choose_fresh_seed(43), 43)
        self.assertGreaterEqual(RUNNER.choose_fresh_seed(-1), 1_000)

    def test_output_flag_and_parallel_summary_report(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            copy = root / "estimator"
            shutil.copytree(ESTIMATOR_TEMPLATE, copy)
            official_dir = root / "official"
            fresh_dir = root / "fresh"
            out_dir = root / "out"

            # Fresh-seed with --output works even before results.csv exists.
            self.assertEqual(
                self.run_main(copy, "--fresh-seed", "900", "--output", str(fresh_dir / "f.csv"))[0],
                0,
            )
            self.assertFalse((copy / "results.csv").exists())

            # Official run with --output writes only to the requested file.
            self.assertEqual(
                self.run_main(copy, "--output", str(official_dir / "o.csv"))[0],
                0,
            )
            self.assertFalse((copy / "results.csv").exists())

            argv = [
                "summarize_submission_run.py",
                "--submission",
                str(copy),
                "--mode",
                "evaluate",
                "--official-dir",
                str(official_dir),
                "--fresh-dir",
                str(fresh_dir),
                "--fresh-seed",
                "900",
                "--merged-output",
                str(out_dir / "results.csv"),
                "--merged-fresh-output",
                str(out_dir / "fresh-results.csv"),
                "--report-output",
                str(out_dir / "report.md"),
            ]
            with patch("sys.argv", argv), contextlib.redirect_stdout(io.StringIO()):
                code = SUMMARIZER.main()
            self.assertEqual(code, 0)
            self.assertTrue((out_dir / "results.csv").is_file())
            self.assertTrue((out_dir / "fresh-results.csv").is_file())
            report = (out_dir / "report.md").read_text(encoding="utf-8")
            self.assertIn("`fitted-models`", report)
            self.assertIn("Fresh-Seed Generalization Check (seed `900`)", report)

            # Check mode detects an altered saved estimate and still writes the report.
            shutil.copyfile(out_dir / "results.csv", copy / "results.csv")
            with (copy / "results.csv").open(encoding="utf-8", newline="") as fh:
                saved_rows = list(csv.DictReader(fh))
            saved_rows[0]["mi_nats"] = str(float(saved_rows[0]["mi_nats"]) + 0.25)
            RUNNER.write_rows(copy / "results.csv", saved_rows)

            check_argv = [
                "summarize_submission_run.py",
                "--submission",
                str(copy),
                "--mode",
                "check",
                "--official-dir",
                str(official_dir),
                "--tolerance",
                "1e-6",
                "--report-output",
                str(out_dir / "check-report.md"),
            ]
            with patch("sys.argv", check_argv), contextlib.redirect_stdout(io.StringIO()):
                check_code = SUMMARIZER.main()
            self.assertEqual(check_code, 1)
            check_report = (out_dir / "check-report.md").read_text(encoding="utf-8")
            self.assertIn("**FAIL**", check_report)
            self.assertIn("[DIFF]", check_report)


class EstimatorRankingTests(unittest.TestCase):
    """Rank a copy of the archived gaussian results as if it had been submitted."""

    @classmethod
    def setUpClass(cls):
        cls.official = {
            suite: SITE_DATA.read_suite_rows(suite, path)
            for suite, path in (
                *SITE_DATA.SUITE_FILES.items(),
                ("vector-vector", SITE_DATA.VECTOR_VECTOR_FILE),
            )
        }

    def submit(self, folder, status="verified", edit=None, **meta):
        path = Path(folder) / "demo"
        path.mkdir()
        base = json.loads(
            (ESTIMATOR_TEMPLATE / "metadata.json").read_text(encoding="utf-8")
        )
        base.update(id="demo", status=status, verified_by="Maintainer", **meta)
        (path / "metadata.json").write_text(json.dumps(base), encoding="utf-8")
        rows = [
            {**row, "method": "demo"}
            for suite in SITE_DATA.SUITE_FILES
            for row in self.official[suite]
            if row["method"] == "gaussian"
        ]
        rows = edit(rows) if edit else rows
        with (path / "results.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

    def build(self, **options):
        with tempfile.TemporaryDirectory() as folder:
            self.submit(folder, **options)
            with (
                patch.object(SITE_DATA, "ESTIMATORS_DIR", Path(folder)),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                return SITE_DATA.build_payload()

    def test_verified_submission_is_ranked_and_pending_is_not(self):
        payload = self.build()
        by_method = {row["method"]: row for row in payload["leaderboard"]}
        self.assertEqual(len(by_method), len(self.build(status="pending")["leaderboard"]) + 1)
        score = "overall_equal_suite_rmse_nats"
        self.assertEqual(by_method["demo"][score], by_method["gaussian"][score])
        self.assertFalse(by_method["demo"]["vector_vector_supported"])
        self.assertEqual(
            by_method["demo"]["code_path"], "submissions/estimators/demo/estimator.py"
        )
        self.assertNotIn("demo", {row["method"] for row in self.build(status="pending")["leaderboard"]})

    def test_low_dim_ranking_without_other_results(self):
        def low_rows(_):
            scores = (1, 2, 3, 4)
            rows = []
            for suite, score in zip(SITE_DATA.low.SUITES, scores):
                for row in SITE_DATA.read_suite_rows(suite, SITE_DATA.LOW_DIM_FILE, combined=True):
                    if row["method"] == "gaussian":
                        rows.append({**row, "method": "demo", "mi_nats": row["true_mi_nats"] - score,
                                     "error_nats": -score})
            return rows

        payload = self.build(rankings=["vector-low-dim"], edit=low_rows)
        self.assertNotIn("demo", {r["method"] for r in payload["leaderboard"]})
        entry = next(r for r in payload["low_dim_leaderboard"] if r["method"] == "demo")
        self.assertEqual(entry["coverage_count"], 120)
        self.assertAlmostEqual(entry["equal_suite_rmse_nats"], math.sqrt(7.5))
        self.assertAlmostEqual(entry["geom_mean_rmse_nats"], 24**0.25)
        self.assertEqual(entry["max_suite_rmse_nats"], 4)
        self.assertEqual(len(entry["cases"]), 60)
        for change in (
            lambda rows: rows[1:],
            lambda rows: rows + [rows[0]],
            lambda rows: [{**rows[0], "y_features": 9}, *rows[1:]],
            lambda rows: [{**rows[0], "mi_nats": "nan"}, *rows[1:]],
        ):
            with self.assertRaises(ValueError):
                self.build(rankings=["vector-low-dim"], edit=lambda rows: change(low_rows(rows)))

    def test_rejects_incomplete_or_altered_results(self):
        def easier(rows):
            first = rows[0]
            truth = first["true_mi_nats"] + 0.1
            changed = {**first, "true_mi_nats": truth, "error_nats": first["mi_nats"] - truth}
            return [changed, *rows[1:]]

        for options, message in (
            ({"edit": lambda rows: rows[1:]}, "must cover exactly"),
            ({"edit": easier}, "true MI differs"),
            ({"edit": lambda rows: [{**r, "method": "x"} for r in rows]}, "another method"),
            ({"strengths": ""}, "strengths"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                self.build(**options)

    def test_ingests_wall_time_and_fresh_results_and_rejects_overlapping_fresh_seed(self):
        with tempfile.TemporaryDirectory() as folder:
            self.submit(
                folder,
                edit=lambda rows: [{**r, "wall_time_s": "4.5"} for r in rows],
            )
            fresh_rows = [
                {**row, "method": "demo", "seed": 2027, "wall_time_s": "4.2"}
                for suite in SITE_DATA.SUITE_FILES
                for row in self.official[suite]
                if row["method"] == "gaussian"
            ]
            fresh_path = Path(folder) / "demo" / "fresh_results.csv"
            with fresh_path.open("w", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(file, fresh_rows[0].keys())
                writer.writeheader()
                writer.writerows(fresh_rows)
            with (
                patch.object(SITE_DATA, "ESTIMATORS_DIR", Path(folder)),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                payload = SITE_DATA.build_payload()
            by_method = {row["method"]: row for row in payload["leaderboard"]}
            self.assertEqual(by_method["demo"]["wall_time_s"], 4.5)
            self.assertEqual(by_method["demo"]["fresh_seed"], 2027)
            self.assertAlmostEqual(by_method["demo"]["fresh_delta_nats"], 0.0, places=12)

            # Overlapping official seeds (including vector-vector seed 73) must be rejected.
            for bad_seed in (41, 73):
                bad_rows = [{**r, "seed": bad_seed} for r in fresh_rows]
                with fresh_path.open("w", encoding="utf-8", newline="") as file:
                    writer = csv.DictWriter(file, bad_rows[0].keys())
                    writer.writeheader()
                    writer.writerows(bad_rows)
                with (
                    patch.object(SITE_DATA, "ESTIMATORS_DIR", Path(folder)),
                    contextlib.redirect_stdout(io.StringIO()),
                    self.assertRaisesRegex(ValueError, "overlaps official seeds"),
                ):
                    SITE_DATA.build_payload()


if __name__ == "__main__":
    unittest.main()
