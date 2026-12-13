import json
import tempfile
import unittest
from pathlib import Path

from src.dataset.expanded import file_hash
from src.dataset.prepare import MANIFEST
from src.reverse.expanded import SUBSET, matched_subset
from src.reverse.full_matrix import digest, load_batches, validate_records
from src.reverse.score_full_matrix import script_totals


class FullMatrixTest(unittest.TestCase):
    def setUp(self):
        self.pairs = [("0", "first", "reference"), ("1", "second", "ref")]
        self.rows = [dict(id=i, source=s, reference=r, translation="", pivot_en="")
                     for i, s, r in self.pairs]

    def test_rejects_missing_duplicate_reordered_and_changed_pairs(self):
        invalid = [self.rows[:1], [self.rows[0], self.rows[0]], self.rows[::-1],
                   [self.rows[0], {**self.rows[1], "reference": "changed"}]]
        for rows in invalid:
            with self.assertRaises(ValueError):
                validate_records(rows, self.pairs, pivot=True)

    def test_pivot_requires_a_string_and_preserves_empty_generations(self):
        validate_records(self.rows, self.pairs, pivot=True)
        without_pivot = [{key: val for key, val in row.items() if key != "pivot_en"} for row in self.rows]
        validate_records(without_pivot, self.pairs, pivot=False)
        with self.assertRaisesRegex(ValueError, "translated field"):
            validate_records(without_pivot, self.pairs, pivot=True)
        with self.assertRaisesRegex(ValueError, "unresolved"):
            validate_records([self.rows[0], {**self.rows[1], "failed": True}], self.pairs, pivot=True)

    def test_resume_checks_range_content_and_configuration(self):
        with tempfile.TemporaryDirectory() as saved:
            root = Path(saved)
            part = {"records": self.rows[:1], "records_sha256": digest(self.rows[:1]),
                    "configuration_sha256": "expected", "evidence": {"start": 0, "count": 1}}
            path = root / "000000.json"
            path.write_text(json.dumps(part), encoding="utf-8")
            self.assertEqual(load_batches(root, self.pairs, True, "expected")[0], self.rows[:1])
            with self.assertRaises(ValueError):
                load_batches(root, self.pairs, True, "wrong")
            part["records"][0]["translation"] = "changed"
            path.write_text(json.dumps(part), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_batches(root, self.pairs, True, "expected")

    def test_script_counts_keep_other_and_empty_separate(self):
        self.assertEqual(script_totals(["Latin", "Кирилл", "Latin Кирилл", "123", " "]),
                         {"latin_only": 1, "cyrillic_only": 1, "mixed": 1, "other": 1, "empty": 1})

    def test_pilot_still_selects_the_same_first_100(self):
        ids = json.loads(MANIFEST.read_bytes())["ids"]
        baseline = [{"id": identifier} for identifier in ids]
        pilot = matched_subset(baseline, {"ids": ids, "frozen_manifest_sha256": file_hash(MANIFEST)},
                               MANIFEST, SUBSET)
        self.assertEqual([row["id"] for row in pilot], ids[:100])
