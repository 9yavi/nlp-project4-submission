import json
import tempfile
import unittest
from pathlib import Path

from src.dataset.prepare import DATASET, KAZAKH, ROOT, UZBEK, align, fixture_alignment, read_language, verify_manifest


class AlignmentTests(unittest.TestCase):
    def write_rows(self, directory, language, ids, split="dev"):
        code, script = language.split("_")
        path = directory / f"flores-dev-{language}.jsonl"
        path.write_text("".join(json.dumps({"id": identifier, "text": f"row {identifier} {language}",
                                            "split": split, "iso_639_3": code, "iso_15924": script}) + "\n"
                                for identifier in ids), encoding="utf-8")
        return path

    def test_checked_in_fixture(self):
        self.assertEqual(fixture_alignment(ROOT / "tests/fixtures/translations.jsonl"), 2)

    def test_alignment_preserves_uzbek_order_and_joins_by_id(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            self.write_rows(directory, UZBEK, [2, "1"])
            self.write_rows(directory, KAZAKH, ["1", "2"])
            rows, audit = align(directory, "dev", expected_count=2)
        self.assertEqual([row[0] for row in rows], ["2", "1"])
        self.assertEqual(rows[0][2], f"row 2 {KAZAKH}")
        self.assertFalse(audit["same_input_order"])

    def test_duplicate_mismatched_count_id_and_split_fail(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            path = self.write_rows(directory, UZBEK, [1, "1"])
            with self.assertRaisesRegex(ValueError, "duplicate ID"):
                read_language(path, "dev", UZBEK, 2)
            path = self.write_rows(directory, UZBEK, [1])
            with self.assertRaisesRegex(ValueError, "expected 2 rows"):
                read_language(path, "dev", UZBEK, 2)
            self.write_rows(directory, KAZAKH, [2])
            with self.assertRaisesRegex(ValueError, "ID sets differ"):
                align(directory, "dev", expected_count=1)
            self.write_rows(directory, KAZAKH, [1], split="devtest")
            with self.assertRaisesRegex(ValueError, "unexpected split"):
                align(directory, "dev", expected_count=1)

    def test_manifest_rejects_a_changed_export_fingerprint(self):
        revision = "a" * 40
        fingerprints = {UZBEK: "a", KAZAKH: "b"}
        rows = [("11", "Uzbek", "Kazakh")]
        with tempfile.TemporaryDirectory() as temp:
            manifest = Path(temp) / "heldout.json"
            manifest.write_text(json.dumps({"dataset": DATASET, "dataset_revision": revision, "split": "devtest",
                                            "source_lang": UZBEK, "target_lang": KAZAKH, "ids": ["11"],
                                            "alignment": {"devtest": {"sha256": fingerprints}}}), encoding="utf-8")
            self.assertEqual(len(verify_manifest(manifest, rows, {"sha256": fingerprints}, revision)), 64)
            with self.assertRaisesRegex(ValueError, "fingerprints"):
                verify_manifest(manifest, rows, {"sha256": {UZBEK: "changed", KAZAKH: "b"}}, revision)
