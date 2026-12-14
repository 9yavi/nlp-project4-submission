"""Phase 1 offline unit tests for M3 I/O safety, blinding, prompts, and providers."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.judging.blinding import (
    build_blind_assignments,
    build_sample_declaration,
    decode_vote,
    load_blind_key,
    present_blind_pair,
    sample_frozen_ids,
    save_blind_key,
    swap_mapping,
)
from src.judging.io_safety import (
    DATASET,
    DATASET_REVISION,
    DEFAULT_MANIFEST,
    FORWARD,
    MODEL,
    MODEL_REVISION,
    PUBLIC_OUTPUT_ROOT,
    REVERSE,
    ROOT,
    assert_no_private_leak,
    ensure_private_directory,
    ensure_public_directory,
    load_frozen_manifest,
    read_translation_records,
    sha256_bytes,
    validate_against_manifest,
    validate_paired_directions,
    write_json_safe,
)
from src.judging.prompts import (
    PROMPT_VERSION,
    build_blind_round_prompt,
    build_reference_round_prompt,
    parse_judge_response,
)
from src.judging.providers import (
    AnthropicProvider,
    GeminiProvider,
    JevTypeSafeProvider,
    MockJudgeProvider,
    OpenAICompatibleProvider,
    create_provider,
    load_dotenv_if_present,
)
from src.translate import BEAMS, MAX_NEW_TOKENS, PIVOT, SEED

FROZEN_MANIFEST_SHA256 = (
    "f47b560a8ecc550a0b9f96cb29a5b25431511eb2e245988eaca5054913299d91"
)
FIXTURE_PATH = ROOT / "tests" / "fixtures" / "translations.jsonl"


class IoSafetyTest(unittest.TestCase):
    def test_load_checked_in_frozen_manifest_has_1012_ids_and_lf_hash(self):
        manifest, digest = load_frozen_manifest(DEFAULT_MANIFEST)
        self.assertEqual(manifest["dataset"], DATASET)
        self.assertEqual(manifest["dataset_revision"], DATASET_REVISION)
        self.assertEqual(manifest["split"], "devtest")
        self.assertEqual(len(manifest["ids"]), 1012)
        self.assertEqual(manifest["ids"][0], "0")
        self.assertEqual(manifest["ids"][-1], "1011")
        self.assertEqual(digest, FROZEN_MANIFEST_SHA256)

    def test_read_fixture_records_and_retain_empty_candidates(self):
        records, digest = read_translation_records(FIXTURE_PATH)
        self.assertEqual(len(records), 2)
        self.assertEqual(len(digest), 64)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "empty-cand.jsonl"
            row = dict(records[0], direct="", pivot="", pivot_en="")
            path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            loaded, _ = read_translation_records(path)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0]["direct"], "")
            self.assertEqual(loaded[0]["pivot_en"], "")

            bad = dict(records[0], source="   ")
            path.write_text(json.dumps(bad) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "nonempty"):
                read_translation_records(path)

    def test_validate_against_manifest_and_paired_directions(self):
        forward_rows, _ = read_translation_records(FIXTURE_PATH)
        reverse_rows = [
            {
                "id": row["id"],
                "source": row["reference"],
                "reference": row["source"],
                "direct": row["source"],
                "pivot_en": row["pivot_en"],
                "pivot": row["source"],
            }
            for row in forward_rows
        ]
        validate_paired_directions(forward_rows, reverse_rows)

        manifest = {
            "dataset": DATASET,
            "dataset_revision": DATASET_REVISION,
            "split": "devtest",
            "ids": [row["id"] for row in forward_rows],
        }
        manifest_sha = sha256_bytes(json.dumps(manifest).encode("utf-8"), normalize_lf=True)
        input_sha = "a" * 64
        settings = {
            "source_lang": "uzn_Latn",
            "target_lang": "kaz_Cyrl",
            "pivot_lang": PIVOT,
            "dataset": DATASET,
            "dataset_revision": DATASET_REVISION,
            "model": MODEL,
            "model_revision": MODEL_REVISION,
            "split": "devtest",
            "sentence_pairs": len(forward_rows),
            "frozen_manifest_sha256": manifest_sha,
            "output_sha256": input_sha,
            "direction": "forward",
            "seed": SEED,
            "num_beams": BEAMS,
            "max_new_tokens": MAX_NEW_TOKENS,
            "do_sample": False,
        }
        validate_against_manifest(
            forward_rows, manifest, manifest_sha, settings, FORWARD, input_sha
        )

        # Reject wrong direction metadata.
        with self.assertRaisesRegex(ValueError, "mismatch"):
            validate_against_manifest(
                forward_rows, manifest, manifest_sha, settings, REVERSE, input_sha
            )

        # Reject broken reverse swap.
        bad_reverse = [dict(reverse_rows[0], source="different"), reverse_rows[1]]
        with self.assertRaisesRegex(ValueError, "does not match forward reference"):
            validate_paired_directions(forward_rows, bad_reverse)

    def test_public_and_private_directory_boundaries(self):
        with self.assertRaisesRegex(ValueError, "must stay inside"):
            ensure_public_directory(ROOT / "results" / "04-errors")

        with self.assertRaisesRegex(ValueError, "outside the repository"):
            ensure_private_directory(ROOT / "runs" / "private")
        with self.assertRaisesRegex(ValueError, "outside the repository"):
            ensure_private_directory(PUBLIC_OUTPUT_ROOT / "private")

        with tempfile.TemporaryDirectory() as tmp:
            external = Path(tmp) / "m3-private"
            ensured = ensure_private_directory(external)
            self.assertTrue(ensured.is_dir())

            nested_public = Path(tmp) / "fake-pub"
            self.assertTrue(
                ensure_public_directory(
                    nested_public / "sub", allowed_root=nested_public
                ).is_dir()
            )

    def test_public_leak_guard_blocks_forbidden_private_keys(self):
        safe = {"direction": FORWARD, "decided_count": 10, "flagged_ids": ["0", "4"]}
        assert_no_private_leak(safe)

        for key in ("source", "reference", "direct", "pivot_en", "mappings", "raw_api_response", "api_key"):
            with self.subTest(forbidden_key=key):
                with self.assertRaisesRegex(ValueError, "forbidden private key"):
                    assert_no_private_leak({"nested": [{key: "secret"}]})

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "out.json"
            with self.assertRaisesRegex(ValueError, "forbidden private key"):
                write_json_safe(path, {"candidate_A": "leaked"}, private=False)
            self.assertFalse(path.exists())


class BlindingTest(unittest.TestCase):
    def test_sampling_is_deterministic_and_preserves_frozen_order(self):
        ids = [str(i) for i in range(1012)]
        sample_a = sample_frozen_ids(ids, 50, seed=42)
        sample_b = sample_frozen_ids(ids, 50, seed=42)
        sample_c = sample_frozen_ids(ids, 50, seed=99)

        self.assertEqual(sample_a, sample_b)
        self.assertEqual(len(sample_a), 50)
        self.assertEqual(len(set(sample_a)), 50)
        self.assertNotEqual(sample_a, sample_c)
        # Order must match frozen manifest order.
        positions = [ids.index(item) for item in sample_a]
        self.assertEqual(positions, sorted(positions))
        # sample_size == 0 selects full set.
        self.assertEqual(sample_frozen_ids(ids, 0, seed=42), ids)

    def test_blind_assignments_swap_and_decode(self):
        ids = [str(i) for i in range(40)]
        fwd = build_blind_assignments(FORWARD, ids, seed=42)
        fwd_repeat = build_blind_assignments(FORWARD, ids, seed=42)
        rev = build_blind_assignments(REVERSE, ids, seed=42)

        self.assertEqual(fwd, fwd_repeat)
        # Independent seeds across directions should not produce identical assignments for 40 items.
        self.assertNotEqual(fwd, rev)

        mapping = fwd["0"]
        swapped = swap_mapping(mapping)
        self.assertEqual(swapped["A"], mapping["B"])
        self.assertEqual(swapped["B"], mapping["A"])
        self.assertEqual(swap_mapping(swapped), mapping)

        # Decoding A in Round 1 and B in Round 2 refers to the exact same route.
        self.assertEqual(decode_vote("A", mapping), decode_vote("B", swapped))
        self.assertEqual(decode_vote("b", mapping), decode_vote("a", swapped))
        self.assertEqual(decode_vote("tie", mapping), "TIE")
        self.assertEqual(decode_vote("REVIEW", mapping), "REVIEW")
        with self.assertRaisesRegex(ValueError, "invalid vote label"):
            decode_vote("C", mapping)

    def test_present_blind_pair_hides_route_names_and_key_persists_privately(self):
        record = {
            "id": "fixture-01",
            "source": "Poyezd soat 9 da ketadi.",
            "reference": "Пойыз сағат 9-да жүреді.",
            "direct": "DIRECT_OUT",
            "pivot_en": "EN_OUT",
            "pivot": "PIVOT_OUT",
        }
        mapping = {"A": "pivot", "B": "direct"}
        presented = present_blind_pair(record, mapping)
        self.assertEqual(
            set(presented.keys()), {"id", "source", "candidate_A", "candidate_B"}
        )
        self.assertEqual(presented["candidate_A"], "PIVOT_OUT")
        self.assertEqual(presented["candidate_B"], "DIRECT_OUT")

        with tempfile.TemporaryDirectory() as tmp:
            key_path = save_blind_key(
                Path(tmp) / "private-keys",
                direction=FORWARD,
                seed=42,
                manifest_sha256=FROZEN_MANIFEST_SHA256,
                input_sha256="b" * 64,
                assignments={"fixture-01": mapping},
            )
            loaded = load_blind_key(key_path)
            self.assertEqual(loaded["mappings"]["fixture-01"], mapping)

        with self.assertRaisesRegex(ValueError, "outside the repository"):
            save_blind_key(
                PUBLIC_OUTPUT_ROOT,
                direction=FORWARD,
                seed=42,
                manifest_sha256=FROZEN_MANIFEST_SHA256,
                input_sha256="b" * 64,
                assignments={"fixture-01": mapping},
            )

        declaration = build_sample_declaration(
            direction=FORWARD,
            manifest_sha256=FROZEN_MANIFEST_SHA256,
            selected_ids=["0", "1"],
            seed=42,
            final_label_policy="r1_r2_agree_else_review_flagged_with_r3_conflict_check",
            prompt_version=PROMPT_VERSION,
            selection_rule="Deterministic seeded sample from frozen devtest IDs.",
        )
        assert_no_private_leak(declaration)


class PromptsAndProvidersTest(unittest.TestCase):
    def test_prompts_hide_system_identities_and_round3_reveals_reference(self):
        sys1, r1 = build_blind_round_prompt(
            direction=FORWARD,
            source="SRC_TEXT",
            candidate_a="CAND_A",
            candidate_b="CAND_B",
            round_number=1,
        )
        sys2, r2 = build_blind_round_prompt(
            direction=FORWARD,
            source="SRC_TEXT",
            candidate_a="CAND_B",
            candidate_b="CAND_A",
            round_number=2,
        )
        self.assertEqual(sys1, sys2)
        self.assertNotIn("Reference translation", r1)
        self.assertNotIn("Reference translation", r2)
        for leaked_term in ("nllb", "direct", "pivot", "english"):
            self.assertNotIn(leaked_term, r1.lower())
            self.assertNotIn(leaked_term, r2.lower())

        _, r3 = build_reference_round_prompt(
            direction=FORWARD,
            source="SRC_TEXT",
            reference="REF_TEXT",
            candidate_a="CAND_A",
            candidate_b="CAND_B",
        )
        self.assertIn("REF_TEXT", r3)
        self.assertIn("Reference translation", r3)

    def test_parse_judge_response_strict_validation(self):
        fenced = (
            "```json\n"
            '{"label": "review", "reason": "Ambiguous verb tense.", '
            '"source_facts": ["9:00"], "critical_spans": ["ketadi"]}\n'
            "```"
        )
        parsed = parse_judge_response(fenced)
        self.assertEqual(parsed["label"], "REVIEW")
        self.assertEqual(parsed["source_facts"], ["9:00"])
        self.assertEqual(parsed["critical_spans"], ["ketadi"])

        with self.assertRaisesRegex(ValueError, "invalid judge label"):
            parse_judge_response('{"label": "MAYBE", "reason": "unsure"}')
        with self.assertRaisesRegex(ValueError, "reason"):
            parse_judge_response('{"label": "A", "reason": "  "}')

    def test_mock_and_http_providers_offline_with_injectable_transport(self):
        mock = MockJudgeProvider(default_label="TIE")
        res = mock.judge("sys", "usr")
        self.assertEqual(parse_judge_response(res.raw_text)["label"], "TIE")
        self.assertEqual(mock.call_count, 1)

        # OpenAI-compatible with transient 429 retry.
        attempts = {"count": 0}

        def openai_transport(url, headers, payload, timeout):
            attempts["count"] += 1
            if attempts["count"] == 1:
                return 429, '{"error": "rate limit"}'
            self.assertEqual(headers["Authorization"], "Bearer test-openai-key")
            self.assertEqual(payload["model"], "gpt-4o-mini")
            return 200, json.dumps({
                "model": "gpt-4o-mini-2024-07-18",
                "choices": [{"message": {"content": '{"label": "A", "reason": "Better fidelity."}'}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 12},
            })

        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-openai-key"}, clear=False):
            provider = OpenAICompatibleProvider(
                "gpt-4o-mini",
                transport=openai_transport,
                max_retries=2,
            )
            with patch("src.judging.providers.time.sleep", return_value=None):
                out = provider.judge("sys", "usr")
        self.assertEqual(attempts["count"], 2)
        self.assertEqual(out.resolved_model, "gpt-4o-mini-2024-07-18")
        self.assertEqual(parse_judge_response(out.raw_text)["label"], "A")

        # Anthropic adapter.
        def anthropic_transport(url, headers, payload, timeout):
            self.assertEqual(headers["x-api-key"], "test-anth-key")
            return 200, json.dumps({
                "model": "claude-3-5-sonnet",
                "content": [{"type": "text", "text": '{"label": "B", "reason": "Matches source."}'}],
                "usage": {"input_tokens": 60, "output_tokens": 15},
            })

        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-anth-key"}, clear=False):
            out = AnthropicProvider("claude-3-5-sonnet", transport=anthropic_transport).judge("sys", "usr")
        self.assertEqual(parse_judge_response(out.raw_text)["label"], "B")

        # Gemini adapter keeps key out of URL.
        def gemini_transport(url, headers, payload, timeout):
            self.assertNotIn("test-gem-key", url)
            self.assertEqual(headers["x-goog-api-key"], "test-gem-key")
            return 200, json.dumps({
                "modelVersion": "gemini-2.5-flash",
                "candidates": [{"content": {"parts": [{"text": '{"label": "TIE", "reason": "Equal."}'}]}}],
                "usageMetadata": {"promptTokenCount": 40},
            })

        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-gem-key"}, clear=False):
            out = GeminiProvider("gemini-2.5-flash", transport=gemini_transport).judge("sys", "usr")
        self.assertEqual(parse_judge_response(out.raw_text)["label"], "TIE")

        # Jev (TypeSafe AI) System One adapter preserves REVIEW and probabilities.
        def jev_transport(url, headers, payload, timeout):
            self.assertEqual(url, "https://api.typesafe.ai/v1/systemone")
            self.assertEqual(headers["Authorization"], "Bearer test-jev-key")
            self.assertEqual(payload["questions"]["verdict"]["type"], "choice")
            self.assertIn("REVIEW", payload["questions"]["verdict"]["criteria"])
            return 200, json.dumps({
                "model": "jev-1.14.0",
                "answers": {
                    "verdict": {
                        "type": "choice",
                        "choice": "REVIEW",
                        "probabilities": {"A": 0.25, "B": 0.25, "TIE": 0.1, "REVIEW": 0.4},
                        "confidence": 0.4,
                    }
                },
                "usage": {"input_tokens": 110, "output_tokens": 10},
            })

        with patch.dict(os.environ, {"TYPESAFE_API_KEY": "test-jev-key"}, clear=False):
            jev = create_provider("jev", "jev-latest", transport=jev_transport)
            self.assertIsInstance(jev, JevTypeSafeProvider)
            out = jev.judge("sys", "usr")
        self.assertEqual(parse_judge_response(out.raw_text)["label"], "REVIEW")
        self.assertEqual(out.structured_override["raw_choice"], "REVIEW")
        self.assertEqual(out.structured_override["confidence"], 0.4)

    def test_missing_key_raises_clean_error_and_dotenv_loads_without_overwriting(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "OPENAI_API_KEY"):
                OpenAICompatibleProvider("gpt-4o-mini").judge("s", "u")

        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text(
                '# comment\nNEW_TEST_VAR="hello"\nEXISTING_VAR=from_file\n',
                encoding="utf-8",
            )
            with patch.dict(os.environ, {"EXISTING_VAR": "from_env"}, clear=False):
                os.environ.pop("NEW_TEST_VAR", None)
                loaded = load_dotenv_if_present(env_file)
                self.assertEqual(loaded, ["NEW_TEST_VAR"])
                self.assertEqual(os.environ["NEW_TEST_VAR"], "hello")
                self.assertEqual(os.environ["EXISTING_VAR"], "from_env")
                os.environ.pop("NEW_TEST_VAR", None)


if __name__ == "__main__":
    unittest.main()
