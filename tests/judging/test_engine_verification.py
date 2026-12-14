"""Comprehensive offline verification tests for the M3 three-round AI judging engine.

Uses clearly labelled synthetic test fixtures only. Makes zero live API calls.
"""

from __future__ import annotations

import http.client
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.judging.blinding import (
    build_blind_assignments,
    decode_vote,
    swap_mapping,
)
from src.judging.io_safety import (
    DEFAULT_MANIFEST,
    FORWARD,
    REVERSE,
    assert_no_private_leak,
    load_frozen_manifest,
    validate_paired_directions,
)
from src.judging.prompts import parse_judge_response
from src.judging.providers import GeminiProvider, MockJudgeProvider
from src.judging.three_round import (
    judge_single_item,
    run_three_round_evaluation,
)


def _synthetic_records(ids: list[str], *, reverse: bool = False) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for item_id in ids:
        uz = f"SYNTH_UZ_{item_id}"
        kk = f"SYNTH_KK_{item_id}"
        rows.append({
            "id": item_id,
            "source": kk if reverse else uz,
            "reference": uz if reverse else kk,
            "direct": f"SYNTH_DIRECT_{'REV' if reverse else 'FWD'}_{item_id}",
            "pivot_en": f"SYNTH_EN_{'REV' if reverse else 'FWD'}_{item_id}",
            "pivot": f"SYNTH_PIVOT_{'REV' if reverse else 'FWD'}_{item_id}",
        })
    return rows


class EngineFailureScenariosTest(unittest.TestCase):
    def test_invalid_ai_responses_missing_fields_and_invalid_labels(self):
        invalid_payloads = (
            ("", "empty"),
            ("Not JSON at all", "JSON object"),
            ('["A", "B"]', "JSON object"),
            ('{"label": "A"}', "reason"),
            ('{"reason": "Missing label"}', "label"),
            ('{"label": "C", "reason": "Unsupported option."}', "invalid judge label"),
            ('{"label": "DIRECT", "reason": "Must not return route name."}', "invalid judge label"),
            ('{"label": "A", "reason": "ok", "source_facts": 123}', "list of strings"),
            ('{"label": "A", "reason": "ok", "confidence": 1.5}', "out of range"),
            ('{"label": "A", "reason": "ok", "confidence": -0.1}', "out of range"),
            ('{"label": "A", "reason": "ok", "confidence": true}', "confidence"),
            ('{"label": "A", "reason": "ok", "confidence": "very_high"}', "invalid judge 'confidence'"),
        )
        for raw, expected_err in invalid_payloads:
            with self.subTest(raw=raw):
                with self.assertRaisesRegex(ValueError, expected_err):
                    parse_judge_response(raw)

    def test_low_confidence_string_and_numeric_escalate_to_review_while_preserving_raw(self):
        rec = _synthetic_records(["0"])[0]
        mapping_r1 = {"A": "direct", "B": "pivot"}

        # Judge returns A/B consistently for direct, but reports confidence="low" in Round 1.
        def low_conf_str_responder(sys_p, usr_p, call_index):
            a_block = usr_p.split("Translation A:\n", 1)[1].split("\n\nTranslation B:", 1)[0]
            lbl = "A" if "SYNTH_DIRECT_FWD_0" in a_block else "B"
            conf = "low" if call_index == 1 else "high"
            return {"label": lbl, "confidence": conf, "reason": "Low confidence in R1."}

        res_str = judge_single_item(
            rec,
            direction=FORWARD,
            mapping_r1=mapping_r1,
            provider=MockJudgeProvider(responder=low_conf_str_responder),
        )
        self.assertEqual(res_str["decoded_votes"], {"round_1": "direct", "round_2": "direct", "round_3": "direct"})
        self.assertEqual(res_str["raw_votes"]["round_1"]["confidence"], "low")
        self.assertTrue(res_str["flags"]["low_confidence_detected"])
        self.assertTrue(res_str["flags"]["flagged_for_human_review"])
        self.assertEqual(res_str["final_label"], "REVIEW")

        # Numeric confidence 0.35 below threshold 0.60 also escalates to REVIEW.
        def low_conf_num_responder(sys_p, usr_p, call_index):
            return {"label": "TIE", "confidence": 0.35, "reason": "Uncertain tie."}

        res_num = judge_single_item(
            rec,
            direction=FORWARD,
            mapping_r1=mapping_r1,
            provider=MockJudgeProvider(responder=low_conf_num_responder),
            low_confidence_threshold=0.60,
        )
        self.assertEqual(res_num["raw_votes"]["round_1"]["confidence"], 0.35)
        self.assertTrue(res_num["flags"]["low_confidence_detected"])
        self.assertEqual(res_num["final_label"], "REVIEW")

    def test_gemini_adapter_skips_thought_parts_and_retries_timeouts_and_connections(self):
        # 1) Gemini 2.5 thinking part (thought=True) with curly braces must NOT break JSON parsing.
        def gemini_thought_transport(url, headers, payload, timeout):
            return 200, json.dumps({
                "modelVersion": "gemini-2.5-flash",
                "candidates": [{
                    "content": {
                        "parts": [
                            {"thought": True, "text": "Analyzing {candidate A} vs {candidate B}..."},
                            {"text": '{"label": "B", "confidence": "high", "reason": "Candidate B preserves facts."}'},
                        ]
                    }
                }],
                "usageMetadata": {"promptTokenCount": 90, "candidatesTokenCount": 25},
            })

        with patch.dict(os.environ, {"GEMINI_API_KEY": "synthetic-key"}, clear=False):
            out = GeminiProvider("gemini-2.5-flash", transport=gemini_thought_transport).judge("s", "u")
        parsed = parse_judge_response(out.raw_text)
        self.assertEqual(parsed["label"], "B")
        self.assertEqual(parsed["confidence"], "high")

        # 2) TimeoutError, ConnectionResetError, and RemoteDisconnected all retry cleanly.
        for exc_factory in (
            lambda: TimeoutError("read timed out"),
            lambda: ConnectionResetError("connection reset"),
            lambda: http.client.RemoteDisconnected("remote closed"),
        ):
            with self.subTest(exc=type(exc_factory()).__name__):
                attempts = {"n": 0}

                def flaky_transport(url, headers, payload, timeout):
                    attempts["n"] += 1
                    if attempts["n"] < 3:
                        raise exc_factory()
                    return 200, json.dumps({
                        "modelVersion": "gemini-2.5-flash",
                        "candidates": [{"content": {"parts": [{"text": '{"label": "TIE", "confidence": "high", "reason": "Equal."}'}]}}],
                    })

                with patch.dict(os.environ, {"GEMINI_API_KEY": "synthetic-key"}, clear=False):
                    with patch("src.judging.providers.time.sleep", return_value=None):
                        res = GeminiProvider("gemini-2.5-flash", transport=flaky_transport, max_retries=3).judge("s", "u")
                self.assertEqual(attempts["n"], 3)
                self.assertEqual(parse_judge_response(res.raw_text)["label"], "TIE")

        # 3) Non-retryable HTTP 400 fails immediately without retrying.
        bad_calls = {"n": 0}

        def bad_req(url, headers, payload, timeout):
            bad_calls["n"] += 1
            return 400, '{"error": "bad request"}'

        with patch.dict(os.environ, {"GEMINI_API_KEY": "synthetic-key"}, clear=False):
            with self.assertRaisesRegex(RuntimeError, "HTTP 400"):
                GeminiProvider("gemini-2.5-flash", transport=bad_req, max_retries=3).judge("s", "u")
        self.assertEqual(bad_calls["n"], 1)

    def test_duplicate_ids_and_corrupted_ab_swap_mappings_are_rejected(self):
        # Corrupted A/B mappings rejected by swap_mapping and decode_vote.
        for bad_map in (
            {"A": "direct", "B": "direct"},
            {"A": "pivot", "B": "pivot"},
            {"A": "direct", "C": "pivot"},
        ):
            with self.subTest(bad_map=bad_map):
                with self.assertRaisesRegex(ValueError, "invalid blind A/B mapping"):
                    swap_mapping(bad_map)
                with self.assertRaisesRegex(ValueError, "invalid blind A/B mapping"):
                    decode_vote("A", bad_map)

        # Duplicate input IDs rejected before any API call.
        dup_rows = _synthetic_records(["0", "1"])
        dup_rows[1]["id"] = "0"
        with tempfile.TemporaryDirectory() as priv_tmp, tempfile.TemporaryDirectory() as pub_tmp:
            with self.assertRaisesRegex(ValueError, "unique"):
                run_three_round_evaluation(
                    records=dup_rows,
                    direction=FORWARD,
                    provider=MockJudgeProvider(),
                    private_output_dir=Path(priv_tmp) / "p",
                    public_output_dir=Path(pub_tmp) / "pub",
                    public_allowed_root=Path(pub_tmp) / "pub",
                )


class InterruptedResumeAndScaleTest(unittest.TestCase):
    def test_interrupted_run_resumes_without_duplicates_data_loss_or_direction_mixing(self):
        rows = _synthetic_records(["0", "1", "2", "3", "4"])
        with tempfile.TemporaryDirectory() as priv_tmp, tempfile.TemporaryDirectory() as pub_tmp:
            priv_dir = Path(priv_tmp) / "priv"
            pub_dir = Path(pub_tmp) / "pub"

            # Crash on item 2 (call 7) -> items 0 and 1 must already be persisted cleanly!
            def crashing_responder(sys_p, usr_p, call_index):
                if call_index == 7:
                    raise RuntimeError("simulated mid-run API outage")
                return {"label": "TIE", "confidence": "high", "reason": "Equal."}

            with self.assertRaisesRegex(RuntimeError, "simulated mid-run API outage"):
                run_three_round_evaluation(
                    records=rows,
                    direction=FORWARD,
                    provider=MockJudgeProvider(responder=crashing_responder),
                    private_output_dir=priv_dir,
                    public_output_dir=pub_dir,
                    public_allowed_root=pub_dir,
                    seed=42,
                    input_sha256="a" * 64,
                )

            journal = priv_dir / "forward-judgments.jsonl"
            partial_rows = [json.loads(line) for line in journal.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([r["id"] for r in partial_rows], ["0", "1"])

            # Resume finishes ONLY items 2, 3, 4 (3*3 = 9 calls, zero duplicates!).
            resume_provider = MockJudgeProvider(default_label="TIE")
            summary = run_three_round_evaluation(
                records=rows,
                direction=FORWARD,
                provider=resume_provider,
                private_output_dir=priv_dir,
                public_output_dir=pub_dir,
                public_allowed_root=pub_dir,
                seed=42,
                input_sha256="a" * 64,
                resume=True,
            )
            self.assertEqual(resume_provider.call_count, 9)
            self.assertEqual(summary["sample"]["sampled_ids"], ["0", "1", "2", "3", "4"])
            final_rows = [json.loads(line) for line in journal.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([r["id"] for r in final_rows], ["0", "1", "2", "3", "4"])

            # Out-of-order resume safety: keep ONLY item "4" in journal, crash on item "1" -> item "4" MUST NOT BE LOST!
            journal.write_text(json.dumps(final_rows[4]) + "\n", encoding="utf-8")

            def crash_on_second_item(sys_p, usr_p, call_index):
                if call_index == 4:
                    raise RuntimeError("crash on item 1")
                return {"label": "TIE", "confidence": "high", "reason": "ok"}

            with self.assertRaisesRegex(RuntimeError, "crash on item 1"):
                run_three_round_evaluation(
                    records=rows,
                    direction=FORWARD,
                    provider=MockJudgeProvider(responder=crash_on_second_item),
                    private_output_dir=priv_dir,
                    public_output_dir=pub_dir,
                    public_allowed_root=pub_dir,
                    seed=42,
                    input_sha256="a" * 64,
                    resume=True,
                )
            preserved_ids = [json.loads(l)["id"] for l in journal.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(preserved_ids, ["0", "4"])

            # Duplicate ID injected into journal must be rejected on resume.
            journal.write_text(
                json.dumps(final_rows[0]) + "\n" + json.dumps(final_rows[0]) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "duplicate ID"):
                run_three_round_evaluation(
                    records=rows,
                    direction=FORWARD,
                    provider=MockJudgeProvider(),
                    private_output_dir=priv_dir,
                    public_output_dir=pub_dir,
                    public_allowed_root=pub_dir,
                    seed=42,
                    resume=True,
                )

            # Corrupted Round 2 swap mapping in journal must be rejected on resume.
            corrupt = json.loads(json.dumps(final_rows[0]))
            corrupt["hidden_mappings"]["round_2"] = dict(corrupt["hidden_mappings"]["round_1"])
            journal.write_text(json.dumps(corrupt) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "corrupted Round 2 swap"):
                run_three_round_evaluation(
                    records=rows,
                    direction=FORWARD,
                    provider=MockJudgeProvider(),
                    private_output_dir=priv_dir,
                    public_output_dir=pub_dir,
                    public_allowed_root=pub_dir,
                    seed=42,
                    resume=True,
                )

            # Mixing forward journal into reverse direction must be rejected on resume.
            rev_journal = priv_dir / "reverse-judgments.jsonl"
            rev_journal.write_text(json.dumps(final_rows[0]) + "\n", encoding="utf-8")
            rev_rows = _synthetic_records(["0", "1", "2", "3", "4"], reverse=True)
            with self.assertRaisesRegex(ValueError, "direction"):
                run_three_round_evaluation(
                    records=rev_rows,
                    direction=REVERSE,
                    provider=MockJudgeProvider(),
                    private_output_dir=priv_dir,
                    public_output_dir=pub_dir,
                    public_allowed_root=pub_dir,
                    seed=42,
                    resume=True,
                )

    def test_full_1012_frozen_ids_both_directions_synthetic_verification(self):
        manifest, manifest_sha = load_frozen_manifest(DEFAULT_MANIFEST)
        ids_1012 = manifest["ids"]
        self.assertEqual(len(ids_1012), 1012)

        fwd_rows = _synthetic_records(ids_1012, reverse=False)
        rev_rows = _synthetic_records(ids_1012, reverse=True)
        validate_paired_directions(fwd_rows, rev_rows)

        # Verify independent blind assignments across all 1,012 IDs in both directions.
        fwd_map = build_blind_assignments(FORWARD, ids_1012, seed=42)
        rev_map = build_blind_assignments(REVERSE, ids_1012, seed=42)
        self.assertEqual(len(fwd_map), 1012)
        self.assertEqual(len(rev_map), 1012)
        self.assertNotEqual(fwd_map, rev_map)

        # Verify full 1,012-item dry-run + 20-item synthetic bidirectional run preserve IDs and leak nothing.
        with tempfile.TemporaryDirectory() as priv_tmp, tempfile.TemporaryDirectory() as pub_tmp:
            priv_dir = Path(priv_tmp) / "priv-1012"
            pub_dir = Path(pub_tmp) / "pub-1012"

            fwd_dry = run_three_round_evaluation(
                records=fwd_rows,
                direction=FORWARD,
                provider=MockJudgeProvider(),
                private_output_dir=priv_dir,
                public_output_dir=pub_dir,
                public_allowed_root=pub_dir,
                sample_size=0,
                seed=42,
                manifest_sha256=manifest_sha,
                dry_run=True,
            )
            rev_dry = run_three_round_evaluation(
                records=rev_rows,
                direction=REVERSE,
                provider=MockJudgeProvider(),
                private_output_dir=priv_dir,
                public_output_dir=pub_dir,
                public_allowed_root=pub_dir,
                sample_size=0,
                seed=42,
                manifest_sha256=manifest_sha,
                dry_run=True,
            )
            self.assertEqual(fwd_dry["sample_size"], 1012)
            self.assertEqual(fwd_dry["planned_api_calls"], 3036)
            self.assertEqual(rev_dry["sample_size"], 1012)
            self.assertEqual(rev_dry["planned_api_calls"], 3036)

            # Synthetic 20-item bidirectional execution checking prompt blinding & public safety.
            seen_prompts: list[str] = []

            def audit_responder(sys_p, usr_p, call_index):
                seen_prompts.append(usr_p)
                return {"label": "TIE", "confidence": "high", "reason": "Synthetic tie."}

            run_three_round_evaluation(
                records=fwd_rows,
                direction=FORWARD,
                provider=MockJudgeProvider(responder=audit_responder),
                private_output_dir=priv_dir / "s20-fwd",
                public_output_dir=pub_dir,
                public_allowed_root=pub_dir,
                sample_size=20,
                seed=42,
                manifest_sha256=manifest_sha,
            )
            run_three_round_evaluation(
                records=rev_rows,
                direction=REVERSE,
                provider=MockJudgeProvider(responder=audit_responder),
                private_output_dir=priv_dir / "s20-rev",
                public_output_dir=pub_dir,
                public_allowed_root=pub_dir,
                sample_size=20,
                seed=42,
                manifest_sha256=manifest_sha,
            )
            self.assertEqual(len(seen_prompts), 120)
            pub_text = (pub_dir / "judgments.json").read_text(encoding="utf-8")
            pub_data = json.loads(pub_text)
            assert_no_private_leak(pub_data)
            self.assertIn(FORWARD, pub_data["directions"])
            self.assertIn(REVERSE, pub_data["directions"])
            for leaked in ("SYNTH_UZ_", "SYNTH_KK_", "SYNTH_DIRECT_", "SYNTH_PIVOT_", "SYNTH_EN_"):
                self.assertNotIn(leaked, pub_text)


if __name__ == "__main__":
    unittest.main()
