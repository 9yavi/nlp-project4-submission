import json
import unittest
from pathlib import Path

from src.translate import PIVOT, SOURCE, TARGET, align_rows, compare


class TranslationTest(unittest.TestCase):
    def test_forward_routes_share_aligned_inputs_and_reference(self):
        pairs = align_rows(
            [{"id": 1, "text": "sentence"}],
            [{"id": 1, "text": "reference"}],
        )
        calls = []

        def translate(text, source, target):
            calls.append((text, source, target))
            return f"{target}: {text}"

        records = list(compare(pairs, translate))
        self.assertEqual(
            calls,
            [
                ("sentence", SOURCE, TARGET),
                ("sentence", SOURCE, PIVOT),
                (records[0]["pivot_en"], PIVOT, TARGET),
            ],
        )
        self.assertEqual(records[0]["reference"], "reference")

    def test_fixture_matches_output_fields(self):
        fixture = Path(__file__).parent / "fixtures" / "translations.jsonl"
        records = [json.loads(line) for line in fixture.read_text(encoding="utf-8").splitlines()]
        expected = {"id", "source", "reference", "direct", "pivot_en", "pivot"}
        self.assertTrue(records)
        self.assertEqual(len({record["id"] for record in records}), len(records))
        for record in records:
            self.assertEqual(record.keys(), expected)
            self.assertTrue(all(isinstance(value, str) for value in record.values()))


if __name__ == "__main__":
    unittest.main()
