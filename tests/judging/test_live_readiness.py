"""Final live-readiness audit tests covering all 10 M3 pre-live criteria.

Uses mocked Gemini transports and clearly labelled synthetic fixtures only.
Makes zero network or live API calls.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.judging.blinding import build_blind_assignments, sample_frozen_ids
from src.judging.io_safety import (
    DEFAULT_MANIFEST,
    FORWARD,
    REVERSE,
    assert_no_private_leak,
    load_frozen_manifest,
)
from src.judging.kappa import (
    calibrate_direction,
    compute_cohens_kappa,
    write_calibration_report,
)
from src.judging.providers import GeminiProvider
from src.judging.three_round import (
    estimate_run_cost,
    run_three_round_evaluation,
)


def _synthetic_records(ids: list[str], *, reverse: bool = False) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for item_id in ids:
        rows.append({
            "id": item_id,
            "source": f"SYNTH_KK_SRC_{item_id}" if reverse else f"SYNTH_UZ_SRC_{item_id}",
            "reference": f"SYNTH_UZ_REF_{item_id}" if reverse else f"SYNTH_KK_REF_{item_id}",
            "direct": f"SYNTH_DIRECT_TXT_{item_id}",
            "pivot_en": f"SYNTH_EN_TXT_{item_id}",
            "pivot": f"SYNTH_PIVOT_TXT_{item_id}",
        })
    return rows


def _gemini_ok_body(
    label: str = "A",
    *,
    model_version: str = "gemini-3.5-flash-lite-07-2026",
    prompt_tokens: int = 120,
    output_tokens: int = 40,
    thoughts_tokens: int = 10,
    include_thought_part: bool = False,
) -> str:
    parts = []
    if include_thought_part:
        parts.append({"thought": True, "text": "SYNTH_THOUGHT {internal}"})
    parts.append({
        "text": json.dumps({
            "label": label,
            "confidence": "high",
            "reason": "Synthetic mocked Gemini verdict.",
            "source_facts": ["fact-1"],
            "critical_spans": [],
        })
    })
    return json.dumps({
        "modelVersion": model_version,
        "candidates": [{"content": {"parts": parts}, "finishReason": "STOP"}],
        "usageMetadata": {
            "promptTokenCount": prompt_tokens,
            "candidatesTokenCount": output_tokens,
            "thoughtsTokenCount": thoughts_tokens,
            "totalTokenCount": prompt_tokens + output_tokens + thoughts_tokens,
        },
    })


class LiveReadinessAuditTest(unittest.TestCase):
    def test_01_gemini_request_response_and_safety_block_handling(self):
        captured: list[dict[str, object]] = []

        def mock_transport(url, headers, payload, timeout):
            captured.append({"url": url, "headers": dict(headers), "payload": payload, "timeout": timeout})
            return 200, _gemini_ok_body("B", include_thought_part=True)

        with patch.dict(os.environ, {"GEMINI_API_KEY": "SYNTH-MOCK-KEY"}, clear=False):
            provider = GeminiProvider("gemini-3.5-flash-lite", timeout=30.0, transport=mock_transport)
            resp = provider.judge("SYS_PROMPT", "USR_PROMPT", temperature=1.0, seed=42, max_tokens=256)
            resp_default_temp = provider.judge("SYS_PROMPT", "USR_PROMPT", temperature=None, seed=42, max_tokens=256)

        self.assertEqual(len(captured), 2)
        req = captured[0]
        self.assertEqual(
            req["url"],
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent",
        )
        # API key passed strictly via header, never in URL.
        self.assertEqual(req["headers"]["x-goog-api-key"], "SYNTH-MOCK-KEY")
        self.assertNotIn("SYNTH-MOCK-KEY", str(req["url"]))
        self.assertEqual(req["timeout"], 30.0)
        gen_cfg = req["payload"]["generationConfig"]
        self.assertEqual(gen_cfg["responseMimeType"], "application/json")
        self.assertEqual(gen_cfg["temperature"], 1.0)
        self.assertEqual(gen_cfg["maxOutputTokens"], 256)
        self.assertEqual(gen_cfg["seed"], 42)
        # Omitting temperature (None) leaves it out of generationConfig so Gemini uses its native default.
        self.assertNotIn("temperature", captured[1]["payload"]["generationConfig"])
        self.assertEqual(resp_default_temp.resolved_model, "gemini-3.5-flash-lite-07-2026")
        # Captures actual modelVersion returned by API dynamically (never hardcoded).
        self.assertEqual(resp.resolved_model, "gemini-3.5-flash-lite-07-2026")
        self.assertEqual(resp.usage["promptTokenCount"], 120)
        self.assertEqual(resp.usage["thoughtsTokenCount"], 10)
        self.assertEqual(json.loads(resp.raw_text)["label"], "B")

        # Safety-blocked candidate (content=None, finishReason=SAFETY) raises RuntimeError, not AttributeError.
        def safety_block_transport(url, headers, payload, timeout):
            return 200, json.dumps({"candidates": [{"content": None, "finishReason": "SAFETY"}]})

        with patch.dict(os.environ, {"GEMINI_API_KEY": "SYNTH-MOCK-KEY"}, clear=False):
            with self.assertRaisesRegex(RuntimeError, "SAFETY"):
                GeminiProvider("gemini-3.5-flash-lite", transport=safety_block_transport).judge("s", "u")

        # Empty candidates with promptFeedback.blockReason surfaces the reason clearly.
        def prompt_block_transport(url, headers, payload, timeout):
            return 200, json.dumps({"candidates": [], "promptFeedback": {"blockReason": "PROHIBITED_CONTENT"}})

        with patch.dict(os.environ, {"GEMINI_API_KEY": "SYNTH-MOCK-KEY"}, clear=False):
            with self.assertRaisesRegex(RuntimeError, "PROHIBITED_CONTENT"):
                GeminiProvider("gemini-3.5-flash-lite", transport=prompt_block_transport).judge("s", "u")

    def test_02_pilot_selection_is_10_frozen_ids_deterministic_and_reproducible(self):
        manifest, _ = load_frozen_manifest(DEFAULT_MANIFEST)
        ids = manifest["ids"]
        self.assertEqual(len(ids), 1012)

        pilot_a = sample_frozen_ids(ids, 10, 42)
        pilot_b = sample_frozen_ids(ids, 10, 42)
        self.assertEqual(len(pilot_a), 10)
        self.assertEqual(pilot_a, pilot_b)
        self.assertEqual(len(set(pilot_a)), 10)
        # Preserves frozen manifest order.
        self.assertEqual([int(x) for x in pilot_a], sorted(int(x) for x in pilot_a))

        # Per-item blind A/B mapping for pilot IDs matches full 1,012-item assignments identically.
        for direction in (FORWARD, REVERSE):
            full_map = build_blind_assignments(direction, ids, 42)
            pilot_map = build_blind_assignments(direction, pilot_a, 42)
            for item_id in pilot_a:
                self.assertEqual(pilot_map[item_id], full_map[item_id])

    def test_03_and_05_and_09_pilot_full_separation_cost_estimate_vs_measured_and_privacy(self):
        manifest, manifest_sha = load_frozen_manifest(DEFAULT_MANIFEST)
        all_ids = manifest["ids"]
        synth_records = _synthetic_records(all_ids, reverse=False)
        captured_prompts: list[str] = []

        def mocked_gemini_transport(url, headers, payload, timeout):
            usr = payload["contents"][0]["parts"][0]["text"]
            sys_p = payload["systemInstruction"]["parts"][0]["text"]
            captured_prompts.append(sys_p + "\n" + usr)
            return 200, _gemini_ok_body("A", prompt_tokens=200, output_tokens=50, thoughts_tokens=20)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            priv_pilot = tmp_path / "priv_pilot"
            pub_dir = tmp_path / "pub"
            # Pre-populate a sentinel full judgments.json to verify pilot NEVER overwrites it.
            pub_dir.mkdir(parents=True, exist_ok=True)
            sentinel_full = {"schema_version": 1, "evidence_status": "pending_sentinel", "directions": {}}
            (pub_dir / "judgments.json").write_text(json.dumps(sentinel_full), encoding="utf-8")

            with patch.dict(os.environ, {"GEMINI_API_KEY": "SYNTH-MOCK-KEY"}, clear=False):
                provider = GeminiProvider("gemini-3.5-flash-lite", transport=mocked_gemini_transport)

                # Dry-run produces ESTIMATE_NOT_MEASURED cost block and makes 0 API calls.
                dry = run_three_round_evaluation(
                    records=synth_records,
                    direction=FORWARD,
                    provider=provider,
                    private_output_dir=priv_pilot,
                    public_output_dir=pub_dir,
                    public_allowed_root=pub_dir,
                    sample_size=10,
                    seed=42,
                    manifest_sha256=manifest_sha,
                    evidence_status="pilot",
                    run_mode="pilot",
                    dry_run=True,
                )
                self.assertEqual(len(captured_prompts), 0)
                self.assertEqual(dry["sample_size"], 10)
                self.assertEqual(dry["planned_api_calls"], 30)
                self.assertFalse(dry["requires_full_run_confirmation"])
                self.assertTrue(dry["public_output_file"].endswith("pilot-judgments.json"))
                self.assertEqual(dry["cost_estimate"]["cost_basis"], "ESTIMATE_NOT_MEASURED")
                self.assertGreater(dry["cost_estimate"]["estimated_input_tokens"], 0)
                self.assertGreater(dry["cost_estimate"]["estimated_cost_usd"], 0.0)

                # Pilot cannot target judgments.json explicitly.
                with self.assertRaisesRegex(ValueError, "must never write to judgments.json"):
                    run_three_round_evaluation(
                        records=synth_records,
                        direction=FORWARD,
                        provider=provider,
                        private_output_dir=priv_pilot,
                        public_output_dir=pub_dir,
                        public_allowed_root=pub_dir,
                        sample_size=10,
                        run_mode="pilot",
                        public_filename="judgments.json",
                        dry_run=True,
                    )

                # Full mode rejects partial sample_size.
                with self.assertRaisesRegex(ValueError, "full run_mode requires all"):
                    run_three_round_evaluation(
                        records=synth_records,
                        direction=FORWARD,
                        provider=provider,
                        private_output_dir=tmp_path / "priv_bad_full",
                        public_output_dir=pub_dir,
                        public_allowed_root=pub_dir,
                        sample_size=10,
                        run_mode="full",
                        dry_run=True,
                    )

                # Execute mocked 10-item pilot -> writes pilot-judgments.json ONLY, never touches judgments.json!
                pilot_summary = run_three_round_evaluation(
                    records=synth_records,
                    direction=FORWARD,
                    provider=provider,
                    private_output_dir=priv_pilot,
                    public_output_dir=pub_dir,
                    public_allowed_root=pub_dir,
                    sample_size=10,
                    seed=42,
                    manifest_sha256=manifest_sha,
                    evidence_status="pilot",
                    run_mode="pilot",
                )

            self.assertEqual(len(captured_prompts), 30)
            # Verify full judgments.json remained completely untouched!
            self.assertEqual(
                json.loads((pub_dir / "judgments.json").read_text(encoding="utf-8")),
                sentinel_full,
            )
            # Verify pilot-judgments.json has MEASURED_FROM_API_USAGE usage & cost and zero private leaks.
            pilot_pub = json.loads((pub_dir / "pilot-judgments.json").read_text(encoding="utf-8"))
            assert_no_private_leak(pilot_pub)
            self.assertEqual(pilot_pub["evidence_status"], "pilot")
            self.assertEqual(pilot_pub["run_mode"], "pilot")
            usage_cost = pilot_summary["usage_and_cost"]
            self.assertEqual(usage_cost["cost_basis"], "MEASURED_FROM_API_USAGE")
            self.assertEqual(usage_cost["total_api_calls"], 30)
            self.assertEqual(usage_cost["calls_with_usage"], 30)
            self.assertEqual(usage_cost["measured_input_tokens"], 30 * 200)
            self.assertEqual(usage_cost["measured_output_tokens"], 30 * 50)
            self.assertEqual(usage_cost["measured_thoughts_tokens"], 30 * 20)
            self.assertEqual(usage_cost["measured_total_tokens"], 30 * 270)
            self.assertEqual(usage_cost["pricing_source"], "reference_table:gemini-3.5-flash-lite")
            self.assertEqual(usage_cost["pricing_per_1m_usd"], {"input": 0.3, "output": 2.5})
            self.assertEqual(pilot_summary["provenance"]["resolved_models"], ["gemini-3.5-flash-lite-07-2026"])
            expected_usd = round((6000 / 1e6) * 0.30 + ((1500 + 600) / 1e6) * 2.50, 6)
            self.assertEqual(usage_cost["measured_cost_usd"], expected_usd)

        # Verify no prompt ever leaked route names or blind key markers.
        for prompt_text in captured_prompts:
            low = prompt_text.lower()
            for forbidden in ("nllb", "blind_key", "hidden_mapping", "pivot_en"):
                self.assertNotIn(forbidden, low)

    def test_04_and_06_rate_limit_retries_malformed_recovery_and_corrupted_resume(self):
        records = _synthetic_records(["0", "1", "2", "3"])
        call_counter = {"n": 0}

        # Fail with 429 twice then succeed; fail with malformed JSON on item "2" first call to simulate mid-run crash.
        def flaky_transport(url, headers, payload, timeout):
            call_counter["n"] += 1
            if call_counter["n"] in (1, 2):
                return 429, '{"error": {"message": "Rate limit exceeded"}}'
            if call_counter["n"] == 9:  # item "2" round 1 -> malformed JSON text
                return 200, json.dumps({
                    "modelVersion": "gemini-3.5-flash-lite-07-2026",
                    "candidates": [{"content": {"parts": [{"text": "NOT_JSON_RESPONSE"}]}}],
                })
            return 200, _gemini_ok_body("A")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            priv = tmp_path / "priv"
            pub = tmp_path / "pub"

            with patch.dict(os.environ, {"GEMINI_API_KEY": "SYNTH-MOCK-KEY"}, clear=False):
                with patch("src.judging.providers.time.sleep", return_value=None):
                    provider = GeminiProvider("gemini-3.5-flash-lite", max_retries=3, transport=flaky_transport)
                    with self.assertRaisesRegex(ValueError, "JSON object"):
                        run_three_round_evaluation(
                            records=records,
                            direction=FORWARD,
                            provider=provider,
                            private_output_dir=priv,
                            public_output_dir=pub,
                            public_allowed_root=pub,
                            run_mode="pilot",
                        )

                    # Items "0" and "1" were atomically checkpointed before item "2" failed!
                    journal_path = priv / "forward-judgments.jsonl"
                    partial_rows = [json.loads(ln) for ln in journal_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
                    self.assertEqual([r["id"] for r in partial_rows], ["0", "1"])

                    # Resume completes items "2" and "3" with zero duplicates.
                    summary = run_three_round_evaluation(
                        records=records,
                        direction=FORWARD,
                        provider=provider,
                        private_output_dir=priv,
                        public_output_dir=pub,
                        public_allowed_root=pub,
                        run_mode="pilot",
                        resume=True,
                    )
            self.assertEqual(summary["coverage"]["total_items"], 4)
            final_rows = [json.loads(ln) for ln in journal_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual([r["id"] for r in final_rows], ["0", "1", "2", "3"])

            # Corrupt a completed record's final_label and verify resume rejects it immediately.
            final_rows[1]["final_label"] = "CORRUPTED_LABEL"
            journal_path.write_text("\n".join(json.dumps(r) for r in final_rows) + "\n", encoding="utf-8")
            with patch.dict(os.environ, {"GEMINI_API_KEY": "SYNTH-MOCK-KEY"}, clear=False):
                with self.assertRaisesRegex(ValueError, "invalid or missing final_label"):
                    run_three_round_evaluation(
                        records=records,
                        direction=FORWARD,
                        provider=GeminiProvider("gemini-3.5-flash-lite", transport=flaky_transport),
                        private_output_dir=priv,
                        public_output_dir=pub,
                        public_allowed_root=pub,
                        run_mode="pilot",
                        resume=True,
                    )

    def test_07_and_08_reviewer_1_id_alignment_and_kappa_tie_review_handling(self):
        # AI IDs in reverse order vs reviewer_1 IDs, with extra AI-only and human-only IDs.
        ai_by_id = {"30": "direct", "20": "REVIEW", "10": "TIE", "40": "pivot", "99": "direct"}
        human_r1 = {"10": "TIE", "20": "direct", "30": "direct", "40": "direct", "77": "pivot"}

        report = calibrate_direction(
            direction=FORWARD,
            ai_decisions_by_id=ai_by_id,
            human_decisions_by_id=human_r1,
            per_reviewer_decisions={"reviewer_1": human_r1},
            evidence_status="pilot",
        )
        self.assertEqual(report["alignment"]["overlapping_item_count"], 4)
        self.assertEqual(report["alignment"]["excluded_ai_only_count"], 1)
        self.assertEqual(report["alignment"]["excluded_human_only_count"], 1)
        self.assertEqual(report["alignment"]["reviewer_count"], 1)
        # Single reviewer -> inter_reviewer_agreement is empty (never calculated!).
        self.assertEqual(report["inter_reviewer_agreement"], {})

        # ID "20" excluded as REVIEW; IDs "10" (TIE=TIE), "30" (direct=direct), "40" (pivot vs direct) matched!
        agg = report["ai_vs_human"]
        self.assertEqual(agg["matched_decisions_count"], 3)
        self.assertEqual(agg["excluded_review_count"], 1)
        self.assertEqual(agg["review_breakdown"]["excluded_review_ids"], ["20"])
        self.assertEqual(agg["confusion_matrix"]["counts"]["TIE"]["TIE"], 1)
        self.assertEqual(agg["disagreement_count"], 1)
        self.assertEqual(agg["disagreements"][0]["id"], "40")
        self.assertEqual(agg["tie_handling"], "TIE is counted as a valid decision; REVIEW is excluded as an abstention.")

        # Writing calibration.json preserves top-level evidence_status and passes privacy guard.
        with tempfile.TemporaryDirectory() as tmp:
            out_path = write_calibration_report(
                report,
                public_output_dir=Path(tmp),
                public_allowed_root=Path(tmp),
            )
            pub = json.loads(out_path.read_text(encoding="utf-8"))
            assert_no_private_leak(pub)
            self.assertEqual(pub["evidence_status"], "pilot")

    def test_10_full_live_evaluation_cannot_start_accidentally_without_explicit_approval(self):
        manifest, manifest_sha = load_frozen_manifest(DEFAULT_MANIFEST)
        synth_records = _synthetic_records(manifest["ids"])
        api_calls = {"n": 0}

        def should_not_be_called(url, headers, payload, timeout):
            api_calls["n"] += 1
            return 200, _gemini_ok_body("A")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            priv = tmp_path / "priv_full"
            pub = tmp_path / "pub"

            with patch.dict(os.environ, {"GEMINI_API_KEY": "SYNTH-MOCK-KEY"}, clear=False):
                provider = GeminiProvider("gemini-3.5-flash-lite", transport=should_not_be_called)

                # 1) Full 1,012-item dry-run works and flags requires_full_run_confirmation=True.
                dry = run_three_round_evaluation(
                    records=synth_records,
                    direction=FORWARD,
                    provider=provider,
                    private_output_dir=priv,
                    public_output_dir=pub,
                    public_allowed_root=pub,
                    sample_size=0,
                    manifest_sha256=manifest_sha,
                    evidence_status="held_out",
                    run_mode="full",
                    dry_run=True,
                )
                self.assertEqual(api_calls["n"], 0)
                self.assertEqual(dry["planned_api_calls"], 3036)
                self.assertTrue(dry["requires_full_run_confirmation"])
                self.assertEqual(dry["cost_estimate"]["cost_basis"], "ESTIMATE_NOT_MEASURED")

                # 2) Omitting confirm_full_run on full run REFUSES before any API call!
                with self.assertRaisesRegex(ValueError, "--confirm-full-run"):
                    run_three_round_evaluation(
                        records=synth_records,
                        direction=FORWARD,
                        provider=provider,
                        private_output_dir=priv,
                        public_output_dir=pub,
                        public_allowed_root=pub,
                        sample_size=0,
                        manifest_sha256=manifest_sha,
                        evidence_status="held_out",
                        run_mode="full",
                    )
                self.assertEqual(api_calls["n"], 0)

                # 3) Even omitting run_mode on a >20-item live run REFUSES without confirm_full_run!
                with self.assertRaisesRegex(ValueError, "--confirm-full-run"):
                    run_three_round_evaluation(
                        records=synth_records,
                        direction=FORWARD,
                        provider=provider,
                        private_output_dir=priv,
                        public_output_dir=pub,
                        public_allowed_root=pub,
                        sample_size=25,
                    )
                self.assertEqual(api_calls["n"], 0)

                # 4) Explicit confirm_full_run=True permits running a small full-mode dataset (3 items).
                small_records = _synthetic_records(["0", "1", "2"])
                full_summary = run_three_round_evaluation(
                    records=small_records,
                    direction=FORWARD,
                    provider=provider,
                    private_output_dir=tmp_path / "priv_small_full",
                    public_output_dir=pub,
                    public_allowed_root=pub,
                    sample_size=0,
                    evidence_status="held_out",
                    run_mode="full",
                    confirm_full_run=True,
                )
                self.assertEqual(api_calls["n"], 9)
                self.assertEqual(full_summary["run_mode"], "full")
                self.assertTrue((pub / "judgments.json").is_file())


if __name__ == "__main__":
    unittest.main()
