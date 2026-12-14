"""Offline tests for Gemini HTTP 429 rate-limit handling, pacing, and safe resume.

Uses mocked transports and synthetic fixtures only. Makes zero network calls.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.judging.io_safety import FORWARD
from src.judging.providers import (
    GeminiProvider,
    inspect_rate_limit_error,
    parse_duration_seconds,
    post_json_with_retry,
)
from src.judging.three_round import run_three_round_evaluation


def _gemini_ok_body(label: str = "A") -> str:
    return json.dumps({
        "modelVersion": "gemini-3.5-flash-lite",
        "candidates": [{
            "content": {
                "parts": [{
                    "text": json.dumps({
                        "label": label,
                        "confidence": "high",
                        "reason": "Synthetic rate-limit test verdict.",
                        "source_facts": [],
                        "critical_spans": [],
                    })
                }]
            },
            "finishReason": "STOP",
        }],
        "usageMetadata": {
            "promptTokenCount": 100,
            "candidatesTokenCount": 30,
            "thoughtsTokenCount": 0,
            "totalTokenCount": 130,
        },
    })


def _google_429_body(
    *,
    quota_id: str,
    quota_metric: str,
    retry_delay: str | None = None,
    message: str = "You exceeded your current quota.",
) -> str:
    details: list[dict[str, object]] = [
        {
            "@type": "type.googleapis.com/google.rpc.QuotaFailure",
            "violations": [
                {
                    "quotaMetric": quota_metric,
                    "quotaId": quota_id,
                    "quotaValue": "15",
                }
            ],
        }
    ]
    if retry_delay is not None:
        details.append({
            "@type": "type.googleapis.com/google.rpc.RetryInfo",
            "retryDelay": retry_delay,
        })
    return json.dumps({
        "error": {
            "code": 429,
            "message": message,
            "status": "RESOURCE_EXHAUSTED",
            "details": details,
        }
    })


class RateLimitAndQuotaHandlingTest(unittest.TestCase):
    def test_parse_duration_and_inspect_rpm_tpm_rpd_metadata(self):
        self.assertEqual(parse_duration_seconds("42s"), 42.0)
        self.assertEqual(parse_duration_seconds("12.5s"), 12.5)
        self.assertEqual(parse_duration_seconds("1m15s"), 75.0)
        self.assertIsNone(parse_duration_seconds("invalid"))

        rpm_body = _google_429_body(
            quota_id="GenerateRequestsPerMinutePerProjectPerModel-FreeTier",
            quota_metric="generativelanguage.googleapis.com/generate_content_free_tier_requests",
            retry_delay="28s",
        )
        rpm_info = inspect_rate_limit_error(rpm_body)
        self.assertEqual(rpm_info["quota_type"], "rpm")
        self.assertTrue(rpm_info["retryable"])
        self.assertEqual(rpm_info["retry_delay_seconds"], 28.0)
        self.assertEqual(rpm_info["retry_delay_source"], "retryDelay")

        rpd_body = _google_429_body(
            quota_id="GenerateRequestsPerDayPerProjectPerModel-FreeTier",
            quota_metric="generativelanguage.googleapis.com/generate_content_free_tier_requests",
            retry_delay="3600s",
        )
        rpd_info = inspect_rate_limit_error(rpd_body)
        self.assertEqual(rpd_info["quota_type"], "rpd")
        self.assertFalse(rpd_info["retryable"])

        tpm_body = _google_429_body(
            quota_id="GenerateContentInputTokensPerModelPerMinute-FreeTier",
            quota_metric="generativelanguage.googleapis.com/generate_content_free_tier_input_token_count",
            retry_delay="14s",
        )
        tpm_info = inspect_rate_limit_error(tpm_body)
        self.assertEqual(tpm_info["quota_type"], "tpm")
        self.assertTrue(tpm_info["retryable"])

    def test_http_429_respects_retry_after_header(self):
        attempts = {"n": 0}
        sleeps: list[float] = []

        def transport(url, headers, payload, timeout):
            attempts["n"] += 1
            if attempts["n"] == 1:
                return 429, '{"error": {"message": "Rate limit hit"}}', {"Retry-After": "12"}
            return 200, '{"ok": true}', {}

        with patch("src.judging.providers.time.sleep", side_effect=sleeps.append):
            out = post_json_with_retry(
                "https://example.invalid/v1",
                {},
                {},
                max_retries=2,
                max_retry_wait_seconds=60.0,
                transport=transport,
            )
        self.assertEqual(out, {"ok": True})
        self.assertEqual(attempts["n"], 2)
        self.assertEqual(sleeps, [12.5])

    def test_http_429_respects_google_retry_delay_and_stops_when_exceeding_max_wait(self):
        attempts = {"n": 0}
        sleeps: list[float] = []

        def transport_ok_after_delay(url, headers, payload, timeout):
            attempts["n"] += 1
            if attempts["n"] == 1:
                return 429, _google_429_body(
                    quota_id="GenerateRequestsPerMinutePerProjectPerModel-FreeTier",
                    quota_metric="requests_per_minute",
                    retry_delay="24s",
                )
            return 200, '{"ok": true}'

        with patch("src.judging.providers.time.sleep", side_effect=sleeps.append):
            out = post_json_with_retry(
                "https://example.invalid/v1",
                {},
                {},
                max_retries=2,
                max_retry_wait_seconds=60.0,
                transport=transport_ok_after_delay,
            )
        self.assertEqual(out, {"ok": True})
        self.assertEqual(sleeps, [24.5])

        # Server requests 120s > max_retry_wait_seconds=60s -> stops immediately without sleeping or retrying!
        too_long_calls = {"n": 0}
        too_long_sleeps: list[float] = []

        def transport_too_long(url, headers, payload, timeout):
            too_long_calls["n"] += 1
            return 429, _google_429_body(
                quota_id="GenerateRequestsPerMinutePerProjectPerModel-FreeTier",
                quota_metric="requests_per_minute",
                retry_delay="120s",
            )

        with patch("src.judging.providers.time.sleep", side_effect=too_long_sleeps.append):
            with self.assertRaisesRegex(RuntimeError, "exceeds max_retry_wait_seconds"):
                post_json_with_retry(
                    "https://example.invalid/v1",
                    {},
                    {},
                    max_retries=3,
                    max_retry_wait_seconds=60.0,
                    transport=transport_too_long,
                )
        self.assertEqual(too_long_calls["n"], 1)
        self.assertEqual(too_long_sleeps, [])

    def test_http_429_rpd_daily_quota_stops_immediately_without_retrying(self):
        calls = {"n": 0}
        sleeps: list[float] = []

        def rpd_transport(url, headers, payload, timeout):
            calls["n"] += 1
            return 429, _google_429_body(
                quota_id="GenerateRequestsPerDayPerProjectPerModel-FreeTier",
                quota_metric="generativelanguage.googleapis.com/generate_content_free_tier_requests",
                retry_delay="10s",
            )

        with patch("src.judging.providers.time.sleep", side_effect=sleeps.append):
            with self.assertRaisesRegex(RuntimeError, "Daily quota exhausted.*quota_type=rpd"):
                post_json_with_retry(
                    "https://example.invalid/v1",
                    {},
                    {},
                    max_retries=3,
                    max_retry_wait_seconds=90.0,
                    transport=rpd_transport,
                )
        self.assertEqual(calls["n"], 1)
        self.assertEqual(sleeps, [])

    def test_http_429_missing_retry_metadata_uses_bounded_backoff_and_terminates(self):
        calls = {"n": 0}
        sleeps: list[float] = []

        def always_429(url, headers, payload, timeout):
            calls["n"] += 1
            return 429, '{"error": {"code": 429, "message": "Too many requests"}}'

        with patch("src.judging.providers.time.sleep", side_effect=sleeps.append):
            with self.assertRaisesRegex(RuntimeError, "quota_type=rate_limit_unknown"):
                post_json_with_retry(
                    "https://example.invalid/v1",
                    {},
                    {},
                    max_retries=3,
                    backoff_seconds=1.5,
                    max_retry_wait_seconds=90.0,
                    transport=always_429,
                )
        self.assertEqual(calls["n"], 4)  # 1 initial + 3 retries, never infinite
        self.assertEqual(sleeps, [1.5, 3.0, 6.0])

    def test_gemini_request_pacing_and_resume_without_duplicate_completed_items(self):
        # 1) Pacing test: 4.5s minimum spacing between consecutive calls (0 sleep before call #1).
        fake_now = {"t": 100.0}
        sleeps: list[float] = []

        def fake_monotonic():
            return fake_now["t"]

        def fake_sleep(secs: float):
            sleeps.append(round(secs, 4))
            fake_now["t"] += secs

        def ok_transport(url, headers, payload, timeout):
            fake_now["t"] += 1.0  # Simulate 1.0s API round-trip
            return 200, _gemini_ok_body("A")

        with patch.dict(os.environ, {"GEMINI_API_KEY": "SYNTH-MOCK-KEY"}, clear=False):
            with patch("src.judging.providers.time.monotonic", side_effect=fake_monotonic):
                with patch("src.judging.providers.time.sleep", side_effect=fake_sleep):
                    prov = GeminiProvider(
                        "gemini-3.5-flash-lite",
                        request_delay=4.5,
                        transport=ok_transport,
                    )
                    prov.judge("s", "u")
                    prov.judge("s", "u")
                    prov.judge("s", "u")
        # Call 1: no sleep; Call 2 & Call 3: each starts immediately after previous finished -> waits 4.5s.
        self.assertEqual(sleeps, [4.5, 4.5])

        # 2) Simulate 10-item pilot stopping at item #6 (5 completed) then resuming cleanly without duplicates!
        pilot_ids = ["18", "38", "166", "206", "601", "623", "653", "746", "992", "1001"]
        records = [
            {
                "id": i,
                "source": f"SYNTH_UZ_{i}",
                "reference": f"SYNTH_KK_{i}",
                "direct": f"SYNTH_DIRECT_{i}",
                "pivot_en": f"SYNTH_EN_{i}",
                "pivot": f"SYNTH_PIVOT_{i}",
            }
            for i in pilot_ids
        ]
        call_count = {"n": 0}

        def stop_after_15_transport(url, headers, payload, timeout):
            call_count["n"] += 1
            if call_count["n"] == 16:
                return 429, _google_429_body(
                    quota_id="GenerateRequestsPerDayPerProjectPerModel-FreeTier",
                    quota_metric="requests_per_day",
                )
            return 200, _gemini_ok_body("A")

        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            priv = t / "priv_pilot"
            pub = t / "pub"
            with patch.dict(os.environ, {"GEMINI_API_KEY": "SYNTH-MOCK-KEY"}, clear=False):
                # Phase 1: completes 5 items (15 calls), halts on item #6.
                with self.assertRaisesRegex(RuntimeError, "Daily quota exhausted"):
                    run_three_round_evaluation(
                        records=records,
                        direction=FORWARD,
                        provider=GeminiProvider(
                            "gemini-3.5-flash-lite",
                            request_delay=0.0,
                            transport=stop_after_15_transport,
                        ),
                        private_output_dir=priv,
                        public_output_dir=pub,
                        public_allowed_root=pub,
                        evidence_status="pilot",
                        run_mode="pilot",
                    )

                key_path = priv / "forward-blind-key.json"
                key_bytes_before = key_path.read_bytes()
                journal_path = priv / "forward-judgments.jsonl"
                partial_ids = [
                    json.loads(ln)["id"]
                    for ln in journal_path.read_text(encoding="utf-8").splitlines()
                    if ln.strip()
                ]
                self.assertEqual(partial_ids, ["18", "38", "166", "206", "601"])

                # Phase 2: resume makes ONLY 15 new calls (for the remaining 5 items) and preserves blind key unchanged!
                resumed_calls = {"n": 0}

                def resume_transport(url, headers, payload, timeout):
                    resumed_calls["n"] += 1
                    return 200, _gemini_ok_body("A")

                summary = run_three_round_evaluation(
                    records=records,
                    direction=FORWARD,
                    provider=GeminiProvider(
                        "gemini-3.5-flash-lite",
                        request_delay=0.0,
                        transport=resume_transport,
                    ),
                    private_output_dir=priv,
                    public_output_dir=pub,
                    public_allowed_root=pub,
                    evidence_status="pilot",
                    run_mode="pilot",
                    resume=True,
                )

                self.assertEqual(resumed_calls["n"], 15)
                self.assertEqual(key_path.read_bytes(), key_bytes_before)
                final_ids = [
                    json.loads(ln)["id"]
                    for ln in journal_path.read_text(encoding="utf-8").splitlines()
                    if ln.strip()
                ]
                self.assertEqual(final_ids, pilot_ids)
                self.assertEqual(summary["coverage"]["total_items"], 10)


if __name__ == "__main__":
    unittest.main()
