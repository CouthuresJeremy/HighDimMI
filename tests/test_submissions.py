"""Check submitted challenges and the metadata shown on the website."""

import contextlib
import importlib.util
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHALLENGES = ROOT / "submissions" / "challenges"


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


VERIFIER = _load_script("verify_submission")
SITE_DATA = _load_script("build_site_data")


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


if __name__ == "__main__":
    unittest.main()
