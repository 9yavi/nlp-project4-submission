import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.forward.run_extra import main, translate_record
from src.forward.score import read_records


class ExtraRoutesTest(unittest.TestCase):
    def test_pivot_records_intermediate_and_scores_an_empty_first_hop(self):
        result, _ = translate_record("source", None, lambda text: "English", str.lower)
        self.assertEqual(result, {"translation": "english", "pivot_en": "English"})
        result, _ = translate_record("source", None, lambda text: "", self.fail)
        self.assertEqual(result, {"translation": "", "pivot_en": ""})

    def test_one_route_schema_accepts_direct_and_requires_intermediate_for_pivot(self):
        row = {"id": "1", "source": "source", "reference": "ref", "translation": "output"}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "predictions.jsonl"
            path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            records, _ = read_records(path, "direct")
            self.assertEqual(records, [row])
            with self.assertRaisesRegex(ValueError, "pivot_en"):
                read_records(path, "pivot")


    def test_cli_writes_one_aligned_route_and_settings(self):
        fixture = Path(__file__).resolve().parents[1] / "fixtures" / "translations.jsonl"
        with tempfile.TemporaryDirectory() as folder:
            settings = Path(folder) / "baseline.settings.json"
            output = Path(folder) / "extra.jsonl"
            settings.write_text(json.dumps({"split": "dev", "sentence_pairs": 2}), encoding="utf-8")
            args = [
                "run_extra", str(fixture), "--settings", str(settings), "--system",
                "m2m100", "--route", "direct", "--revision", "a" * 40, "--output", str(output),
            ]
            result = (str.upper, None, None, ["a" * 40])
            with patch.object(sys, "argv", args), patch(
                "src.forward.run_extra.load_system", return_value=result
            ), patch("builtins.print"):
                main()
            originals, _ = read_records(fixture)
            predictions, _ = read_records(output, "direct")
            self.assertEqual([row["id"] for row in predictions], [row["id"] for row in originals])
            self.assertEqual(
                [row["reference"] for row in predictions], [row["reference"] for row in originals]
            )
            self.assertEqual(predictions[0]["translation"], originals[0]["source"].upper())
            extra = json.loads(output.with_suffix(".settings.json").read_text(encoding="utf-8"))
            self.assertEqual(extra["models"]["facebook/m2m100_418M"], "a" * 40)
            self.assertEqual(extra["route"], "direct")
            self.assertEqual(extra["num_beams"], 4)
