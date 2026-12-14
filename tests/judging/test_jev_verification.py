"""Comprehensive offline verification tests for the M3 Jev / TypeSafe AI bonus.

Uses mock HTTP transport and clearly labelled synthetic fixtures only.
Makes zero live API calls and requires no real TYPESAFE_API_KEY.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.judging.io_safety import FORWARD, REVERSE, assert_no_private_leak
from src.judging.jev_bonus import (
    JEV_STATUS_LEVELS,
    build_jev_status_report,
    compare_jev_with_baseline,
    run_jev_evaluation,
)
from src.judging.providers import JevTypeSafeProvider


def _synthetic_jev_records(n: int = 5, *, reverse: bool = False) -> list[dict[str, str]]:
    tag = "REV" if reverse else "FWD"
    return [
        {
            "id": str(i),
            "source": f"SYNTH_JEV_SRC_{tag}_{i}",
            "reference": f"SYNTH_JEV_REF_{tag}_{i}",
            "direct": f"SYNTH_JEV_X_{tag}_{i}",
            "pivot_en": f"SYNTH_JEV_EN_{tag}_{i}",
            "pivot": f"SYNTH_JEV_Y_{tag}_{i}",
        }
        for i in range(n)
    ]


class JevSchemaAndErrorValidationTest(unittest.TestCase):
    def test_rejects_invalid_base_url_and_threshold_config(self):
        with self.assertRaisesRegex(ValueError, "invalid Jev base_url"):
            JevTypeSafeProvider(base_url="ftp://invalid.example")
        for bad_thresh in (-0.1, 1.5, True):
            with self.subTest(bad_thresh=bad_thresh):
                with self.assertRaisesRegex(ValueError, "review_confidence_threshold"):
                    JevTypeSafeProvider(review_confidence_threshold=bad_thresh)

    def test_handles_missing_confidence_and_probabilities_safely(self):
        def minimal_transport(url, headers, payload, timeout):
            return 200, json.dumps({
                "model": "jev-1.14.0",
                "answers": {"verdict": {"type": "choice", "choice": "TIE"}},
            })

        with patch.dict(os.environ, {"TYPESAFE_API_KEY": "synth-jev-key"}, clear=False):
            res = JevTypeSafeProvider(
                review_confidence_threshold=0.7,
                transport=minimal_transport,
            ).judge("sys", "usr")
        self.assertEqual(res.structured_override["raw_choice"], "TIE")
        self.assertEqual(res.structured_override["label"], "TIE")
        self.assertIsNone(res.structured_override["confidence"])
        self.assertEqual(res.structured_override["probabilities"], {})
        self.assertFalse(res.structured_override["routed_by_threshold"])

    def test_rejects_out_of_range_probabilities_invalid_confidence_and_bad_json(self):
        bad_bodies = (
            ("{not valid json", "invalid JSON"),
            ('["array"]', "non-object JSON"),
            (json.dumps({"answers": {"verdict": {"choice": "INVALID"}}}), "unexpected Jev choice"),
            (json.dumps({"answers": {"verdict": {"choice": "A", "probabilities": "bad"}}}), "must be an object"),
            (json.dumps({"answers": {"verdict": {"choice": "A", "probabilities": {"A": 1.25}}}}), "out of range"),
            (json.dumps({"answers": {"verdict": {"choice": "A", "probabilities": {"A": -0.05}}}}), "out of range"),
            (json.dumps({"answers": {"verdict": {"choice": "A", "probabilities": {"A": True}}}}), "must be a number"),
            (json.dumps({"answers": {"verdict": {"choice": "A", "confidence": 1.5}}}), "confidence out of range"),
            (json.dumps({"answers": {"verdict": {"choice": "A", "confidence": -0.2}}}), "confidence out of range"),
            (json.dumps({"answers": {"verdict": {"choice": "A", "confidence": True}}}), "confidence must be a number"),
        )
        for body, err_pat in bad_bodies:
            with self.subTest(err_pat=err_pat, body=body[:60]):
                with patch.dict(os.environ, {"TYPESAFE_API_KEY": "synth-key"}, clear=False):
                    prov = JevTypeSafeProvider(
                        transport=lambda u, h, p, t, b=body: (200, b),
                        max_retries=0,
                    )
                    with self.assertRaisesRegex(RuntimeError, err_pat):
                        prov.judge("sys", "usr")

    def test_retries_http_503_and_timeouts_and_fails_fast_on_403(self):
        attempts = {"n": 0}

        def flaky(url, headers, payload, timeout):
            attempts["n"] += 1
            if attempts["n"] == 1:
                return 503, '{"error": "service unavailable"}'
            if attempts["n"] == 2:
                raise TimeoutError("read timeout")
            return 200, json.dumps({
                "model": "jev-1.14.0",
                "answers": {
                    "verdict": {
                        "type": "choice",
                        "choice": "B",
                        "probabilities": {"A": 0.1, "B": 0.8, "TIE": 0.05, "REVIEW": 0.05},
                        "confidence": 0.8,
                    }
                },
            })

        with patch.dict(os.environ, {"TYPESAFE_API_KEY": "synth-key"}, clear=False):
            with patch("src.judging.providers.time.sleep", return_value=None):
                res = JevTypeSafeProvider(transport=flaky, max_retries=3).judge("s", "u")
        self.assertEqual(attempts["n"], 3)
        self.assertEqual(res.structured_override["label"], "B")

        calls_403 = {"n": 0}

        def forbidden(url, headers, payload, timeout):
            calls_403["n"] += 1
            return 403, '{"error": "forbidden"}'

        with patch.dict(os.environ, {"TYPESAFE_API_KEY": "secret-do-not-expose"}, clear=False):
            with self.assertRaises(RuntimeError) as ctx:
                JevTypeSafeProvider(transport=forbidden, max_retries=3).judge("s", "u")
        self.assertEqual(calls_403["n"], 1)
        self.assertNotIn("secret-do-not-expose", str(ctx.exception))


class JevBlindResumeStatsAndReportingTest(unittest.TestCase):
    def test_bonus_status_reporting_distinguishes_all_five_lifecycle_levels(self):
        self.assertEqual(
            JEV_STATUS_LEVELS,
            (
                "not_configured",
                "offline_tests_passed",
                "api_configured",
                "pilot_completed",
                "full_evaluation_completed",
            ),
        )
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(build_jev_status_report()["status"], "not_configured")
            self.assertEqual(
                build_jev_status_report(offline_tests_passed=True)["status"],
                "offline_tests_passed",
            )
        with patch.dict(os.environ, {"TYPESAFE_API_KEY": "synthetic-only"}, clear=True):
            rep = build_jev_status_report(offline_tests_passed=True)
            self.assertEqual(rep["status"], "api_configured")
            self.assertTrue(rep["api_configured"])
            self.assertNotIn("synthetic-only", json.dumps(rep))
            self.assertEqual(
                build_jev_status_report(offline_tests_passed=True, pilot_completed=True)["status"],
                "pilot_completed",
            )
            self.assertEqual(
                build_jev_status_report(
                    offline_tests_passed=True,
                    pilot_completed=True,
                    full_evaluation_completed=True,
                )["status"],
                "full_evaluation_completed",
            )

    def test_baseline_comparison_handles_tie_review_disagreements_and_zero_overlap(self):
        comp = compare_jev_with_baseline(
            jev_decisions_by_id={"0": "direct", "1": "pivot", "2": "TIE", "3": "pivot", "4": "REVIEW", "99": "direct"},
            baseline_decisions_by_id={"0": "direct", "1": "pivot", "2": "TIE", "3": "direct", "4": "direct", "88": "pivot"},
        )
        self.assertEqual(comp["overlapping_item_count"], 5)
        self.assertEqual(comp["jev_only_count"], 1)
        self.assertEqual(comp["baseline_only_count"], 1)
        agr = comp["agreement"]
        self.assertEqual(agr["matched_decisions_count"], 4)
        self.assertEqual(agr["excluded_review_count"], 1)
        self.assertEqual(agr["disagreement_count"], 1)
        self.assertEqual(agr["disagreements"][0]["id"], "3")
        self.assertEqual(agr["confusion_matrix"]["counts"]["TIE"]["TIE"], 1)
        self.assertAlmostEqual(agr["cohens_kappa"], round(7 / 11, 6), places=6)

        no_overlap = compare_jev_with_baseline(
            jev_decisions_by_id={"0": "direct"},
            baseline_decisions_by_id={"1": "direct"},
        )
        self.assertEqual(no_overlap["overlapping_item_count"], 0)
        self.assertIsNone(no_overlap["agreement"]["cohens_kappa"])
        self.assertEqual(no_overlap["agreement"]["kappa_status"], "undefined_insufficient_decisions")

    def test_blind_prompts_interrupted_resume_corrupt_journal_and_bidirectional_isolation(self):
        fwd_rows = _synthetic_jev_records(4, reverse=False)
        rev_rows = _synthetic_jev_records(4, reverse=True)
        seen_states: list[str] = []

        def make_transport(*, fail_call: int | None = None):
            counter = {"n": 0}

            def transport(url, headers, payload, timeout):
                counter["n"] += 1
                seen_states.append(payload["state"])
                if fail_call is not None and counter["n"] == fail_call:
                    raise TimeoutError("simulated mid-run Jev outage")
                return 200, json.dumps({
                    "model": "jev-1.14.0",
                    "answers": {
                        "verdict": {
                            "type": "choice",
                            "choice": "TIE",
                            "probabilities": {"A": 0.1, "B": 0.1, "TIE": 0.75, "REVIEW": 0.05},
                            "confidence": 0.75,
                        }
                    },
                })

            return transport, counter

        with tempfile.TemporaryDirectory() as priv_tmp, tempfile.TemporaryDirectory() as pub_tmp:
            priv_dir = Path(priv_tmp) / "jev-priv"
            pub_dir = Path(pub_tmp) / "03-judging"

            # Duplicate input IDs rejected before any API call.
            dup_rows = _synthetic_jev_records(2)
            dup_rows[1]["id"] = "0"
            with self.assertRaisesRegex(ValueError, "unique"):
                run_jev_evaluation(
                    records=dup_rows,
                    direction=FORWARD,
                    private_output_dir=priv_dir,
                    public_output_dir=pub_dir,
                    public_allowed_root=pub_dir,
                )

            # Interrupted run crashes on item 2 (call 7) -> items 0 and 1 saved.
            t_crash, _ = make_transport(fail_call=7)
            with patch.dict(os.environ, {"TYPESAFE_API_KEY": "synth-jev-secret"}, clear=False):
                with self.assertRaisesRegex(RuntimeError, "simulated mid-run Jev outage"):
                    run_jev_evaluation(
                        records=fwd_rows,
                        direction=FORWARD,
                        private_output_dir=priv_dir,
                        public_output_dir=pub_dir,
                        public_allowed_root=pub_dir,
                        seed=42,
                        max_retries=0,
                        transport=t_crash,
                    )

            journal = priv_dir / "forward-jev-judgments.jsonl"
            partial = [json.loads(l) for l in journal.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([r["id"] for r in partial], ["0", "1"])

            # Resume finishes ONLY items 2 and 3 (6 calls) -> bonus_status stays offline_tests_passed!
            t_resume, resume_counter = make_transport()
            with patch.dict(os.environ, {"TYPESAFE_API_KEY": "synth-jev-secret"}, clear=False):
                fwd_summary = run_jev_evaluation(
                    records=fwd_rows,
                    direction=FORWARD,
                    private_output_dir=priv_dir,
                    public_output_dir=pub_dir,
                    public_allowed_root=pub_dir,
                    seed=42,
                    evidence_status="synthetic_verification",
                    transport=t_resume,
                    resume=True,
                )
            self.assertEqual(resume_counter["n"], 6)
            self.assertEqual(fwd_summary["bonus_status"], "offline_tests_passed")

            # Duplicate ID & corrupted Round 2 swap in Jev journal rejected on resume.
            valid_lines = journal.read_text(encoding="utf-8").splitlines()
            journal.write_text(valid_lines[0] + "\n" + valid_lines[0] + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate ID"):
                run_jev_evaluation(
                    records=fwd_rows,
                    direction=FORWARD,
                    private_output_dir=priv_dir,
                    public_output_dir=pub_dir,
                    public_allowed_root=pub_dir,
                    seed=42,
                    resume=True,
                )

            bad_swap = json.loads(valid_lines[0])
            bad_swap["hidden_mappings"]["round_2"] = dict(bad_swap["hidden_mappings"]["round_1"])
            journal.write_text(json.dumps(bad_swap) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "corrupted Round 2 swap"):
                run_jev_evaluation(
                    records=fwd_rows,
                    direction=FORWARD,
                    private_output_dir=priv_dir,
                    public_output_dir=pub_dir,
                    public_allowed_root=pub_dir,
                    seed=42,
                    resume=True,
                )

            # Run Reverse independently into same public dir -> separate sections & zero leaks.
            t_rev, _ = make_transport()
            with patch.dict(os.environ, {"TYPESAFE_API_KEY": "synth-jev-secret"}, clear=False):
                rev_summary = run_jev_evaluation(
                    records=rev_rows,
                    direction=REVERSE,
                    private_output_dir=priv_dir,
                    public_output_dir=pub_dir,
                    public_allowed_root=pub_dir,
                    seed=42,
                    evidence_status="synthetic_verification",
                    transport=t_rev,
                )
            self.assertEqual(rev_summary["bonus_status"], "offline_tests_passed")

            # Verify zero Direct/Pivot/NLLB/English route labels appeared in any state sent to Jev!
            for state_text in seen_states:
                low = state_text.lower()
                for leaked in ("direct", "pivot", "nllb", "english"):
                    self.assertNotIn(leaked, low)

            # Verify public jev.json has both directions and leaks no synthetic text or secret.
            pub_text = (pub_dir / "jev.json").read_text(encoding="utf-8")
            pub_data = json.loads(pub_text)
            assert_no_private_leak(pub_data)
            self.assertIn(FORWARD, pub_data["directions"])
            self.assertIn(REVERSE, pub_data["directions"])
            for secret in ("SYNTH_JEV_SRC_", "SYNTH_JEV_X_", "SYNTH_JEV_Y_", "SYNTH_JEV_EN_", "synth-jev-secret"):
                self.assertNotIn(secret, pub_text)


if __name__ == "__main__":
    unittest.main()
