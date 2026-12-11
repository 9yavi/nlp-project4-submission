import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from src.reverse.adapter import filter_corpus
from src.reverse.expanded import matched_subset, verify_pairs
from src.reverse.run import compare, verify_adapter


class ReverseTests(unittest.TestCase):
    def test_adapter_evaluation_requires_genuine_and_matching_provenance(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            evidence = directory / "task02-training.json"
            metadata = {"model_revision": "model", "dataset_revision": "dataset", "manifest_sha256": "hash",
                        "manifest_commit": "commit", "evidence_status": "genuine"}
            evidence.write_text(json.dumps(metadata), encoding="utf-8")
            verify_adapter(directory, "model", "dataset", "hash", "commit")
            with self.assertRaisesRegex(ValueError, "different frozen benchmark"):
                verify_adapter(directory, "model", "dataset", "changed", "commit")
            evidence.write_text(json.dumps({**metadata, "evidence_status": "synthetic"}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "fixture-trained"):
                verify_adapter(directory, "model", "dataset", "hash", "commit")

    def test_routes_keep_order_and_skip_an_empty_intermediate(self):
        calls = []

        def translate(texts, source, target):
            calls.append((texts, source, target))
            return ["" if text == "fail" and target == "eng_Latn" else f"{target} {text}"
                    for text in texts]

        rows = [("11", "ok", "u1"), ("5", "fail", "u2"), ("9", "next", "u3")]
        records = list(compare(rows, translate, "kaz_Cyrl", "uzn_Latn", batch_size=2))
        self.assertEqual([row["id"] for row in records], ["11", "5", "9"])
        self.assertEqual(calls[:3], [(["ok", "fail"], "kaz_Cyrl", "uzn_Latn"),
                                    (["ok", "fail"], "kaz_Cyrl", "eng_Latn"),
                                    (["eng_Latn ok"], "eng_Latn", "uzn_Latn")])
        self.assertEqual(records[0]["pivot"], "uzn_Latn eng_Latn ok")
        self.assertEqual((records[1]["pivot_en"], records[1]["pivot"]), ("", ""))

    def test_direct_only_has_single_system_schema(self):
        rows = [("1", "source", "reference")]
        output = list(compare(rows, lambda texts, *_: texts, "uzn_Latn", "kaz_Cyrl", direct_only=True))
        self.assertEqual(output, [{"id": "1", "source": "source", "reference": "reference",
                                   "translation": "source"}])

    def test_training_filter_checks_both_languages_and_original_line_counts(self):
        with tempfile.TemporaryDirectory() as temp:
            uz, kk = (Path(temp) / name for name in ("uz", "kk"))
            uz.write_text(" Some INPUT!\nOther source\nAllowed\nAllowed!\nNear source\n\n", encoding="utf-8")
            kk.write_text("first\nTEST REF!\napproved\napproved\nother\nempty\n", encoding="utf-8")
            benchmark = [("hold", "some input", "test ref")]
            matches = lambda text, _: text == "near source"
            pairs, audit = filter_corpus(uz, kk, benchmark, matches)
            self.assertEqual(pairs, [("Allowed", "approved")])
            self.assertEqual(audit, {"input": 6, "empty": 1, "exact_overlap": 2,
                                     "duplicates": 1, "near_overlap": 1, "eligible": 1})
            kk.write_text("first\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "different number"):
                filter_corpus(uz, kk, benchmark, matches)

    def test_expanded_subset_and_source_reference_integrity(self):
        ids = [str(i) for i in range(101)]
        metadata = {"dataset": "d", "dataset_revision": "a" * 40, "split": "devtest",
                    "source_lang": "uzn_Latn", "target_lang": "kaz_Cyrl"}
        baseline = [{"id": identifier, "source": "source", "reference": "reference"} for identifier in ids]
        with tempfile.TemporaryDirectory() as temp:
            full = Path(temp) / "full.json"
            subset = Path(temp) / "subset.json"
            full.write_text(json.dumps({**metadata, "ids": ids}), encoding="utf-8")
            digest = hashlib.sha256(full.read_bytes()).hexdigest()
            subset_data = {**metadata, "ids": ids[:100], "parent_manifest_sha256": digest}
            subset.write_text(json.dumps(subset_data), encoding="utf-8")
            settings = {"ids": ids, "frozen_manifest_sha256": digest}
            self.assertEqual(matched_subset(baseline, settings, full, subset), baseline[:100])
            subset.write_text(json.dumps({**subset_data, "ids": ids[1:]}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "previously declared"):
                matched_subset(baseline, settings, full, subset)
        with self.assertRaisesRegex(ValueError, "source and reference"):
            verify_pairs(baseline[:1], [{**baseline[0], "reference": "changed"}])
