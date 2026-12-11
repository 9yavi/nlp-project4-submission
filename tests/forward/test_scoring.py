import json
import tempfile
import unittest
from pathlib import Path

from src.forward.score import check_holdout, read_records, score

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "translations.jsonl"


class ScoringTest(unittest.TestCase):
    def test_reader_rejects_duplicate_ids(self):
        row = FIXTURE.read_bytes().splitlines()[0] + b"\n"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "duplicate.jsonl"
            path.write_bytes(row * 2)
            with self.assertRaisesRegex(ValueError, "duplicate ID"):
                read_records(path)

    def test_holdout_rejects_reordered_ids(self):
        records, _ = read_records(FIXTURE)
        settings = {"dataset": "fixture", "dataset_revision": "v1"}
        manifest = {**settings, "split": "devtest", "ids": [row["id"] for row in records]}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "frozen.json"
            path.write_text(json.dumps(manifest), encoding="utf-8")
            self.assertEqual(len(check_holdout(path, records, settings)), 64)
            with self.assertRaisesRegex(ValueError, "frozen IDs or order"):
                check_holdout(path, list(reversed(records)), settings)

    def test_scores_compare_same_corpus_and_retain_empty_outputs(self):
        try:
            import sacrebleu  # noqa: F401
        except ModuleNotFoundError as exc:
            if exc.name != "sacrebleu":
                raise
            self.skipTest("install src/forward/requirements.txt for metric tests")
        records, _ = read_records(FIXTURE)
        records[0]["pivot"] = ""
        routes, signatures = score(records)
        self.assertAlmostEqual(routes["direct"]["bleu"], 100)
        self.assertAlmostEqual(routes["direct"]["chrf"], 100)
        self.assertLess(routes["pivot"]["chrf"], routes["direct"]["chrf"])
        self.assertEqual(routes["pivot"]["empty_outputs"], 1)
        self.assertIn("tok:13a", signatures["bleu"])


if __name__ == "__main__":
    unittest.main()
