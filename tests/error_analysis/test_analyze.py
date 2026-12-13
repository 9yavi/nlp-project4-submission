import json
import contextlib
import hashlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.error_analysis.analyze import (
    DIRECTIONS,
    MODEL_REVISION,
    ROOT,
    _ensure_private_directory,
    _script_category,
    _safe_summary,
    _validate_run_metadata,
    _write_text,
    analyze_record,
    analyze_records,
    build_facts_graph,
    compare_facts_graphs,
    extract_facts,
    main,
    read_records,
    validate_paired_directions,
)
from src.error_analysis.exchange import evaluate_exchange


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
        roles = {
            node["value"] for node in graph["nodes"] if node["type"] == "text_role"
        }
        self.assertEqual(
            roles,
            {"source", "reference", "direct", "pivot_en", "pivot"},
        )

    def test_explicit_graph_comparison_preserves_directed_relations(self):
        source = {
            "nodes": [{"id": name} for name in ("aida", "books", "nurlan")],
            "edges": [
                {"subject": "aida", "predicate": "gave", "object": "books"},
                {"subject": "books", "predicate": "to", "object": "nurlan"},
            ],
        }
        candidate = {
            "nodes": [{"id": name} for name in ("aida", "books", "nurlan")],
            "edges": [
                {"subject": "aida", "predicate": "gave", "object": "books"},
            ],
        }
        result = compare_facts_graphs(source, candidate)
        self.assertEqual(result["source_relations"], 2)
        self.assertEqual(result["preserved_relations"], 1)
        self.assertEqual(result["lost_relations"], [("books", "to", "nurlan")])
        self.assertEqual(result["additional_relations"], [])

    def test_reverse_case_explicit_facts_graph_scores_redacted_routes(self):
        evidence_path = (
            ROOT / "results/04-errors/reverse/facts-graph-0.json"
        )
        evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
        source_graph = evidence["source_graph"]
        expected = {
            "direct": (1, 0.5, 1),
            "english_intermediate": (2, 1.0, 0),
            "pivot": (1, 0.5, 1),
            "reference": (2, 1.0, 0),
        }
        for route, (preserved, rate, additional) in expected.items():
            with self.subTest(route=route):
                result = compare_facts_graphs(
                    source_graph, evidence["route_graphs"][route]
                )
                self.assertEqual(result["preserved_relations"], preserved)
                self.assertEqual(result["preservation_rate"], rate)
                self.assertEqual(len(result["additional_relations"]), additional)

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

    def test_extractor_covers_cyrillic_latin_and_english_numbers_and_times(self):
        samples = (
            ("Dilnoza ikki chipta 08:30 da.", "number:2", "time:08:30", "name:dilnoza"),
            ("Айжан екі билет алды 08:30-де.", "number:2", "time:08:30", "name:ayjan"),
            ("Бірі 6 шілдеде жіберілді.", "number:1", "number:6"),
            ("Aida bought two tickets at 08:30.", "number:2", "time:08:30", "name:aida"),
            ("Ali o'n daqiqadan so'ng keldi.", "number:10", "name:ali"),
        )
        for sample in samples:
            text, number, *other_facts = sample
            with self.subTest(text=text):
                ids = {fact["id"] for fact in extract_facts(text)}
                self.assertIn(number, ids)
                for fact_id in other_facts:
                    self.assertIn(fact_id, ids)

    def test_script_categories_cover_latin_cyrillic_mixed_other_and_empty(self):
        examples = {
            "latin_only": "Uzbek Latin",
            "cyrillic_only": "Қазақша",
            "mixed": "English Қазақша",
            "other": "中文",
            "empty": "   ",
        }
        for expected, text in examples.items():
            with self.subTest(expected=expected):
                self.assertEqual(_script_category(text), expected)

    def test_read_records_requires_all_fields_and_retains_empty_candidates(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rows.jsonl"
            row = dict(self.record)
            row["direct"] = ""
            path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            records = read_records(path)
            self.assertEqual(records[0]["direct"], "")
            summary, _ = _safe_summary(
                records, "uzn_Latn → kaz_Cyrl", "a" * 64, None, None, 5
            )
            self.assertEqual(
                summary["fact_preservation"]["direct"]["script_counts"]["empty"], 1
            )

            del row["pivot_en"]
            path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "pivot_en must be a string"):
                read_records(path)
            path.write_text(
                json.dumps(self.record) + "\n" + json.dumps(self.record) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "duplicate ID"):
                read_records(path)

    def test_reverse_rows_must_swap_source_reference_by_frozen_id(self):
        forward = [dict(self.record)]
        reverse = [
            {
                "id": "fixture-01",
                "source": self.record["reference"],
                "reference": self.record["source"],
                "direct": "output",
                "pivot_en": "intermediate",
                "pivot": "output",
            }
        ]
        validate_paired_directions(forward, reverse)
        reverse[0]["source"] = "wrong"
        with self.assertRaisesRegex(ValueError, "reverse source"):
            validate_paired_directions(forward, reverse)
        reverse[0]["id"] = "other-id"
        with self.assertRaisesRegex(ValueError, "IDs must match"):
            validate_paired_directions(forward, reverse)

    def test_safe_export_does_not_contain_sentence_markers(self):
        marker = "UNIQUE_PRIVATE_SENTENCE_MARKER_92814"
        row = dict(self.record, source=marker, direct=marker, pivot_en=marker)
        summary, candidates = _safe_summary(
            [row], "uzn_Latn → kaz_Cyrl", "a" * 64, None, None, 5
        )
        encoded = json.dumps({"summary": summary, "candidates": candidates})
        self.assertNotIn(marker, encoded)
        self.assertEqual(
            summary["fact_preservation"]["direct"]["script_counts"]["latin_only"],
            1,
        )

    def test_settings_validate_ids_manifest_direction_and_output_hash(self):
        source_lang, target_lang = DIRECTIONS["uzn_Latn → kaz_Cyrl"]
        settings = {
            "source_lang": source_lang,
            "target_lang": target_lang,
            "pivot_lang": "eng_Latn",
            "model": "facebook/nllb-200-distilled-600M",
            "model_revision": MODEL_REVISION,
            "split": "devtest",
            "sentence_pairs": 1,
            "frozen_manifest_sha256": "b" * 64,
            "output_sha256": "a" * 64,
            "seed": 42,
            "num_beams": 4,
            "max_new_tokens": 128,
            "do_sample": False,
        }
        _validate_run_metadata(
            settings, [self.record], "uzn_Latn → kaz_Cyrl", "b" * 64, "a" * 64
        )
        settings["source_lang"] = "kaz_Cyrl"
        with self.assertRaisesRegex(ValueError, "source_lang"):
            _validate_run_metadata(
                settings, [self.record], "uzn_Latn → kaz_Cyrl", "b" * 64, "a" * 64
            )

    def test_cli_validates_frozen_order_and_settings_direction(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as output_root, tempfile.TemporaryDirectory() as input_root:
            output_dir = Path(output_root) / "results"
            input_dir = Path(input_root)
            output_dir.mkdir()
            input_path = input_dir / "input.jsonl"
            input_path.write_text(json.dumps(self.record) + "\n", encoding="utf-8")
            input_digest = hashlib.sha256(input_path.read_bytes()).hexdigest()
            manifest = {
                "dataset": "openlanguagedata/flores_plus",
                "dataset_revision": "a" * 40,
                "split": "devtest",
                "ids": ["fixture-01"],
            }
            manifest_path = input_dir / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            manifest_digest = hashlib.sha256(
                manifest_path.read_bytes()
            ).hexdigest()
            settings = {
                "source_lang": "uzn_Latn",
                "target_lang": "kaz_Cyrl",
                "pivot_lang": "eng_Latn",
                "model": "facebook/nllb-200-distilled-600M",
                "model_revision": MODEL_REVISION,
                "split": "devtest",
                "sentence_pairs": 1,
                "frozen_manifest_sha256": manifest_digest,
                "dataset": manifest["dataset"],
                "dataset_revision": manifest["dataset_revision"],
                "output_sha256": input_digest,
                "seed": 42,
                "num_beams": 4,
                "max_new_tokens": 128,
                "do_sample": False,
            }
            settings_path = input_dir / "settings.json"
            settings_path.write_text(json.dumps(settings), encoding="utf-8")

            argv = [
                "analyze",
                str(input_path),
                "--direction",
                "uzn_Latn → kaz_Cyrl",
                "--manifest",
                str(manifest_path),
                "--settings",
                str(settings_path),
                "--output-dir",
                str(output_dir),
            ]
            with patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
                main()
            self.assertTrue((output_dir / "analysis.json").exists())

            settings["source_lang"] = "kaz_Cyrl"
            settings_path.write_text(json.dumps(settings), encoding="utf-8")
            with patch.object(sys, "argv", argv), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    main()

    def test_cli_accepts_reverse_run_only_with_verified_forward_pair(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as output_root, tempfile.TemporaryDirectory() as input_root:
            output_dir = Path(output_root) / "results"
            input_dir = Path(input_root)
            output_dir.mkdir()
            forward_path = input_dir / "forward.jsonl"
            reverse_path = input_dir / "reverse.jsonl"
            forward_path.write_text(json.dumps(self.record) + "\n", encoding="utf-8")
            reverse = {
                "id": self.record["id"],
                "source": self.record["reference"],
                "reference": self.record["source"],
                "direct": "uzbek direct",
                "pivot_en": "English intermediate",
                "pivot": "uzbek pivot",
            }
            reverse_path.write_text(json.dumps(reverse) + "\n", encoding="utf-8")
            manifest = {
                "dataset": "openlanguagedata/flores_plus",
                "dataset_revision": "a" * 40,
                "split": "devtest",
                "ids": [self.record["id"]],
            }
            manifest_path = input_dir / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            manifest_digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
            settings = {
                "source_lang": "kaz_Cyrl",
                "target_lang": "uzn_Latn",
                "pivot_lang": "eng_Latn",
                "model": "facebook/nllb-200-distilled-600M",
                "model_revision": MODEL_REVISION,
                "split": "devtest",
                "sentence_pairs": 1,
                "frozen_manifest_sha256": manifest_digest,
                "dataset": manifest["dataset"],
                "dataset_revision": manifest["dataset_revision"],
                "output_sha256": hashlib.sha256(reverse_path.read_bytes()).hexdigest(),
                "seed": 42,
                "num_beams": 4,
                "max_new_tokens": 128,
                "do_sample": False,
                "direction": "reverse",
            }
            settings_path = input_dir / "settings.json"
            settings_path.write_text(json.dumps(settings), encoding="utf-8")
            argv = [
                "analyze",
                str(reverse_path),
                "--direction",
                "kaz_Cyrl → uzn_Latn",
                "--manifest",
                str(manifest_path),
                "--settings",
                str(settings_path),
                "--paired-forward",
                str(forward_path),
                "--output-dir",
                str(output_dir),
            ]
            with patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
                main()
            summary = json.loads((output_dir / "analysis.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["direction"], "kaz_Cyrl → uzn_Latn")
            self.assertEqual(summary["sentence_pairs"], 1)

            settings["source_lang"] = "uzn_Latn"
            manifest["ids"] = ["other-id"]
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            settings_path.write_text(json.dumps(settings), encoding="utf-8")
            with patch.object(sys, "argv", argv), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    main()

    def test_private_output_rejects_checkout_paths_and_symlinks(self):
        with self.assertRaisesRegex(ValueError, "outside both"):
            _ensure_private_directory(ROOT / "runs" / "unsafe")
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            target = base / "real"
            target.mkdir()
            link = base / "link"
            link.symlink_to(target, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "symlink"):
                _ensure_private_directory(link / "private")

    def test_output_file_symlink_is_rejected(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as output_root, tempfile.TemporaryDirectory() as external:
            output_dir = Path(output_root)
            target = Path(external) / "target.txt"
            target.write_text("unchanged", encoding="utf-8")
            link = output_dir / "analysis.json"
            link.symlink_to(target)
            with self.assertRaisesRegex(ValueError, "symlink"):
                _write_text(link, "must not overwrite")
            self.assertEqual(target.read_text(encoding="utf-8"), "unchanged")

    def test_language_neutral_exchange_runner_checks_returned_relations(self):
        graph = {
            "nodes": [
                {"id": name} for name in ("lee", "parcel", "mina", "garage")
            ],
            "edges": [
                {"subject": "lee", "predicate": "sent", "object": "parcel"},
                {"subject": "parcel", "predicate": "recipient", "object": "mina"},
            ],
        }
        direct_graph = {
            "nodes": graph["nodes"],
            "edges": graph["edges"]
            + [
                {"subject": "parcel", "predicate": "stored_at", "object": "garage"}
            ],
        }
        test = {
            "schema_version": 1,
            "test_id": "neutral-demo",
            "examples": [{"id": "event-1", "source_graph": graph}],
        }
        returned = {
            "schema_version": 1,
            "examples": [
                {
                    "id": "event-1",
                    "systems": {
                        "direct": direct_graph,
                        "pivot": {
                            "nodes": graph["nodes"],
                            "edges": graph["edges"][:1],
                        },
                    },
                }
            ],
        }
        result = evaluate_exchange(test, returned)
        routes = result["results"][0]["routes"]
        self.assertEqual(routes["direct"]["preserved_relations"], 2)
        self.assertEqual(routes["direct"]["additional_relation_count"], 1)
        self.assertEqual(routes["pivot"]["preserved_relations"], 1)
        self.assertEqual(routes["pivot"]["additional_relation_count"], 0)

    def test_cli_writes_only_safe_summary_and_does_not_overwrite_reviewed_cases(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as output_root, tempfile.TemporaryDirectory() as input_root:
            output_dir = Path(output_root) / "results"
            output_dir.mkdir()
            reviewed = output_dir / "cases.jsonl"
            reviewed.write_text('{"keep": true}\n', encoding="utf-8")
            marker = "UNIQUE_PRIVATE_SENTENCE_MARKER_92814"
            row = dict(self.record, source=marker, direct=marker)
            input_path = Path(input_root) / "input.jsonl"
            input_path.write_text(json.dumps(row) + "\n", encoding="utf-8")

            stdout = io.StringIO()
            with patch.object(
                sys,
                "argv",
                [
                    "analyze",
                    str(input_path),
                    "--direction",
                    "uzn_Latn → kaz_Cyrl",
                    "--output-dir",
                    str(output_dir),
                ],
            ), contextlib.redirect_stdout(stdout):
                main()

            public_text = "\n".join(
                path.read_text(encoding="utf-8")
                for path in output_dir.iterdir()
                if path.name != "cases.jsonl"
            )
            self.assertNotIn(marker, public_text)
            self.assertEqual(reviewed.read_text(encoding="utf-8"), '{"keep": true}\n')
            self.assertTrue((output_dir / "candidate-ids.jsonl").is_file())


if __name__ == "__main__":
    unittest.main()
