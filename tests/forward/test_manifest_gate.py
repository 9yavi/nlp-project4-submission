import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from src.translate import DATASET, read_frozen_manifest, select_frozen_rows

ROOT = Path(__file__).resolve().parents[2]
DATASET_REVISION = "a" * 40
MODEL_REVISION = "b" * 40


class ManifestGateTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name) / "frozen.json"
        self.manifest = {
            "dataset": DATASET,
            "split": "devtest",
            "dataset_revision": DATASET_REVISION,
            "ids": ["3", "1"],
        }
        self.path.write_text(json.dumps(self.manifest), encoding="utf-8")

    def test_reads_and_preserves_frozen_order(self):
        manifest, digest = read_frozen_manifest(self.path)
        rows = [("1", "one", "ref"), ("2", "two", "ref"), ("3", "three", "ref")]
        self.assertEqual([row[0] for row in select_frozen_rows(rows, manifest["ids"])], ["3", "1"])
        self.assertEqual(len(digest), 64)

    def test_rejects_unfrozen_and_duplicate_manifest(self):
        for change in ({"dataset_revision": "main"}, {"ids": ["1", "1"]}):
            with self.subTest(change=change):
                self.path.write_text(json.dumps({**self.manifest, **change}), encoding="utf-8")
                with self.assertRaises(ValueError):
                    read_frozen_manifest(self.path)

    def test_rejects_missing_frozen_id(self):
        with self.assertRaisesRegex(ValueError, "missing from the aligned data"):
            select_frozen_rows([("1", "a", "ref")], ["2"])

    def test_devtest_stops_before_loading_models_if_missing_manifest(self):
        run = subprocess.run(
            [sys.executable, "src/translate.py", "--split", "devtest"],
            cwd=ROOT, check=False, text=True, capture_output=True,
        )
        self.assertEqual(run.returncode, 2)
        self.assertIn("--manifest is required for devtest", run.stderr)

    def test_devtest_cannot_override_frozen_revision(self):
        run = subprocess.run(
            [
                sys.executable, "src/translate.py", "--split", "devtest",
                "--manifest", str(self.path), "--model-revision", MODEL_REVISION,
                "--dataset-revision", "other",
            ],
            cwd=ROOT, check=False, text=True, capture_output=True,
        )
        self.assertEqual(run.returncode, 2)
        self.assertIn("conflicts with the frozen manifest", run.stderr)


if __name__ == "__main__":
    unittest.main()
