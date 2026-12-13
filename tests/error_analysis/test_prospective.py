import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from src.error_analysis.prospective import (
    evaluate_annotations,
    score_graph,
    translate_examples,
    validate_examples,
    verify_translation_run,
)


ROOT = Path(__file__).resolve().parents[2]
EXAMPLES_PATH = ROOT / "results/04-errors/prospective/examples.json"


class ProspectiveFactsTest(unittest.TestCase):
    def setUp(self):
        self.payload = json.loads(EXAMPLES_PATH.read_text(encoding="utf-8"))
        self.examples = validate_examples(self.payload)

    def test_graphs_are_frozen_before_both_translation_directions(self):
        self.assertTrue(self.payload["graphs_locked_before_translation"])
        self.assertEqual(len(self.examples), 2)
        self.assertEqual(
            {example["direction"] for example in self.examples},
            {"uzn_Latn → kaz_Cyrl", "kaz_Cyrl → uzn_Latn"},
        )
        for example in self.examples:
            graph = example["source_graph"]
            self.assertGreaterEqual(len(graph["nodes"]), 5)
            self.assertEqual(len(graph["edges"]), 4)

    def test_graph_scorer_reports_omissions_additions_and_role_reversals(self):
        source = self.examples[0]["source_graph"]
        candidate = copy.deepcopy(source)
        candidate["edges"][-1] = {
            "subject": "place:market",
            "predicate": "destination",
            "object": "event:transport",
        }

        result = score_graph(source, candidate)
        self.assertEqual(result["preserved_relations"], 3)
        self.assertEqual(len(result["omitted_relations"]), 1)
        self.assertEqual(len(result["additional_relations"]), 1)
        self.assertEqual(
            result["role_reversals"],
            [
                {
                    "source": [
                        "event:transport",
                        "destination",
                        "place:market",
                    ],
                    "candidate": [
                        "place:market",
                        "destination",
                        "event:transport",
                    ],
                }
            ],
        )

    def test_annotation_evaluator_scores_each_route_and_checks_timestamp(self):
        annotations = {
            "schema_version": 1,
            "annotator": "reviewer-1",
            "annotated_at": "2026-12-13T21:50:00Z",
            "examples": [
                {
                    "id": example["id"],
                    "route_graphs": {
                        route: copy.deepcopy(example["source_graph"])
                        for route in ("direct", "pivot_en", "pivot")
                    },
                }
                for example in self.examples
            ],
        }

        result = evaluate_annotations(self.payload, annotations)
        self.assertEqual(len(result["examples"]), 2)
        self.assertEqual(
            result["examples"][0]["routes"]["direct"]["preservation_rate"], 1.0
        )
        annotations["annotated_at"] = "2026-12-13T21:00:00Z"
        with self.assertRaisesRegex(ValueError, "predate"):
            evaluate_annotations(self.payload, annotations)

    def test_scorer_rejects_non_model_translation_evidence(self):
        records = [
            {
                "id": example["id"],
                "direction": example["direction"],
                "source": example["source"],
                "source_graph": example["source_graph"],
                "direct": "fixture",
                "pivot_en": "fixture",
                "pivot": "fixture",
            }
            for example in self.examples
        ]
        raw = "".join(json.dumps(record) + "\n" for record in records).encode()
        with tempfile.TemporaryDirectory() as directory:
            translations = Path(directory) / "fixture.jsonl"
            translations.write_bytes(raw)
            settings = {
                "evidence_status": "test_fixture",
                "output_sha256": hashlib.sha256(raw).hexdigest(),
                "examples_sha256": hashlib.sha256(
                    EXAMPLES_PATH.read_bytes()
                ).hexdigest(),
            }
            translations.with_suffix(".settings.json").write_text(
                json.dumps(settings), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "genuine model inference"):
                verify_translation_run(
                    self.payload,
                    settings["examples_sha256"],
                    translations,
                )

    def test_existing_translation_route_comparator_handles_both_directions(self):
        calls = []

        def fake_translate(texts, source, target):
            calls.append((source, target, list(texts)))
            return [f"{target}::{text}" for text in texts]

        translators = {
            direction: fake_translate
            for direction in ("uzn_Latn → kaz_Cyrl", "kaz_Cyrl → uzn_Latn")
        }
        records = translate_examples(self.examples, translators)
        self.assertEqual(len(records), 2)
        self.assertEqual(records[0]["direct"], f"kaz_Cyrl::{self.examples[0]['source']}")
        self.assertEqual(records[0]["pivot_en"], f"eng_Latn::{self.examples[0]['source']}")
        self.assertEqual(
            records[1]["direct"], f"uzn_Latn::{self.examples[1]['source']}"
        )
        self.assertEqual(len(calls), 6)


if __name__ == "__main__":
    unittest.main()
