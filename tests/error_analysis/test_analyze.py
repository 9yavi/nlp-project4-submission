import json
import tempfile
import unittest
from pathlib import Path

from src.error_analysis.analyze import (
    analyze_record,
    analyze_records,
    build_facts_graph,
    extract_facts,
    main,
)


class ErrorAnalysisTest(unittest.TestCase):
    def setUp(self):
        self.record = {
            "id": "fixture-01",
            "source": "Poyezd soat 9 da ketadi.",
            "reference": "Пойыз сағат 9-да жүреді.",
            "direct": "Пойыз сағат 9-да жүреді.",
            "pivot_en": "The train leaves at 9.",
            "pivot": "Пойыз сағат 9-да ketedi.",
        }

    def test_extract_facts_normalizes_numbers_and_names(self):
        facts = extract_facts("Dilnoza bought 2 tickets at 09:30.")
        fact_ids = {fact["id"] for fact in facts}
        self.assertIn("number:2", fact_ids)
        self.assertIn("time:09:30", fact_ids)
        self.assertIn("name:dilnoza", fact_ids)

    def test_facts_graph_contains_source_and_route_edges(self):
        graph = build_facts_graph(self.record)
        self.assertEqual(graph["id"], "fixture-01")
        roles = {edge["subject"] for edge in graph["edges"]}
        self.assertEqual(
            roles,
            {"source", "reference", "direct", "pivot_en", "pivot"},
        )

    def test_record_comparison_is_traceable(self):
        analysis = analyze_record(self.record, "uzn_Latn → kaz_Cyrl")
        self.assertEqual(analysis["id"], "fixture-01")
        self.assertIn("fact_preservation", analysis)
        self.assertIn("classification", analysis)
        self.assertIn("facts_graph", analysis)

    def test_aggregate_has_sentence_and_fact_counts(self):
        aggregate = analyze_records([self.record])
        self.assertEqual(aggregate["sentence_pairs"], 1)
        self.assertIn("direct", aggregate["fact_preservation"])
        self.assertIn("pivot", aggregate["fact_preservation"])
        self.assertIn("english_intermediate", aggregate["fact_preservation"])
        self.assertIn("reference", aggregate["fact_preservation"])
        self.assertEqual(len(aggregate["representative_cases"]), 1)


if __name__ == "__main__":
    unittest.main()
