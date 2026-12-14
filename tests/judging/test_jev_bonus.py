"""Phase 5 offline unit tests for Jev (TypeSafe AI) System One bonus integration."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

from src.judging.io_safety import FORWARD, assert_no_private_leak
from src.judging.jev_bonus import probe_jev_schema, run_jev_evaluation
from src.judging.providers import JevTypeSafeProvider, MockJudgeProvider
from src.judging.three_round import run_three_round_evaluation


def _records(n: int = 4) -> list[dict[str, str]]:
    return [
        {
            "id": str(i),
            "source": f"JEV_SRC_{i}",
            "reference": f"JEV_REF_{i}",
            "direct": f"JEV_DIRECT_{i}",
            "pivot_en": f"JEV_EN_{i}",
            "pivot": f"JEV_PIVOT_{i}",
        }
        for i in range(n)
    ]


class JevBonusTest(unittest.TestCase):
    def test_probe_jev_schema_verifies_documented_request_and_response(self):
        def transport(url, headers, payload, timeout):
            self.assertEqual(url, "https://api.typesafe.ai/v1/systemone")
            self.assertEqual(headers["Authorization"], "Bearer secret-jev-token")
            self.assertEqual(payload["model"], "jev-latest")
            self.assertIn("verdict", payload["questions"])
            self.assertEqual(
                set(payload["questions"]["verdict"]["criteria"].keys()),
                {"A", "B", "TIE", "REVIEW"},
            )
            return 200, json.dumps({
                "model": "jev-1.14.0",
                "answers": {
                    "verdict": {
                        "type": "choice",
                        "choice": "A",
                        "probabilities": {"A": 0.88, "B": 0.05, "TIE": 0.04, "REVIEW": 0.03},
                        "confidence": 0.86,
                    }
                },
                "usage": {"input_tokens": 135, "output_tokens": 14},
            })

        with patch.dict(os.environ, {"TYPESAFE_API_KEY": "secret-jev-token"}, clear=False):
            probe = probe_jev_schema(transport=transport)

        self.assertTrue(probe["schema_verified"])
        self.assertEqual(probe["resolved_model"], "jev-1.14.0")
        self.assertEqual(probe["raw_choice"], "A")
        self.assertTrue(probe["has_confidence"])
        self.assertTrue(probe["has_probabilities"])
        self.assertNotIn("secret-jev-token", json.dumps(probe))

    def test_jev_error_handling_auth_timeout_retry_and_malformed(self):
        # 1) HTTP 401 fails immediately without retrying and without leaking API key.
        calls = {"n": 0}

        def auth_fail(url, headers, payload, timeout):
            calls["n"] += 1
            return 401, '{"error": "unauthorized"}'

        with patch.dict(os.environ, {"TYPESAFE_API_KEY": "do-not-leak-999"}, clear=False):
            prov = JevTypeSafeProvider(transport=auth_fail, max_retries=3)
            with self.assertRaises(RuntimeError) as ctx:
                prov.judge("sys", "usr")
        self.assertEqual(calls["n"], 1)
        self.assertIn("HTTP 401", str(ctx.exception))
        self.assertNotIn("do-not-leak-999", str(ctx.exception))

        # 2) Transient timeout (URLError) retries and succeeds.
        retry_calls = {"n": 0}

        def flaky_timeout(url, headers, payload, timeout):
            retry_calls["n"] += 1
            if retry_calls["n"] == 1:
                raise urllib.error.URLError("timed out")
            return 200, json.dumps({
                "model": "jev-1.14.0",
                "answers": {
                    "verdict": {
                        "type": "choice",
                        "choice": "REVIEW",
                        "probabilities": {"A": 0.2, "B": 0.2, "TIE": 0.1, "REVIEW": 0.5},
                        "confidence": 0.45,
                    }
                },
            })

        with patch.dict(os.environ, {"TYPESAFE_API_KEY": "k"}, clear=False):
            with patch("src.judging.providers.time.sleep", return_value=None):
                res = JevTypeSafeProvider(transport=flaky_timeout, max_retries=2).judge("s", "u")
        self.assertEqual(retry_calls["n"], 2)
        self.assertEqual(res.structured_override["label"], "REVIEW")

        # 3) Malformed response (missing answers.verdict) rejected cleanly.
        def malformed(url, headers, payload, timeout):
            return 200, json.dumps({"model": "jev-1.14.0", "answers": {}})

        with patch.dict(os.environ, {"TYPESAFE_API_KEY": "k"}, clear=False):
            with self.assertRaisesRegex(RuntimeError, "missing answers.verdict"):
                JevTypeSafeProvider(transport=malformed, max_retries=0).judge("s", "u")

    def test_jev_three_round_pipeline_review_threshold_and_baseline_comparison(self):
        rows = _records(4)

        # Item 0: direct (high conf 0.92)
        # Item 1: pivot (high conf 0.90)
        # Item 2: TIE (low conf 0.50 -> routed to REVIEW because threshold=0.65!)
        # Item 3: native REVIEW (conf 0.35)
        def jev_transport(url, headers, payload, timeout):
            state = payload["state"]
            if "JEV_SRC_0\n" in state:
                a_block = state.split("Translation A:\n", 1)[1].split("\n\nTranslation B:", 1)[0]
                choice = "A" if "JEV_DIRECT_0" in a_block else "B"
                conf, probs = 0.92, {"A": 0.92, "B": 0.04, "TIE": 0.02, "REVIEW": 0.02}
            elif "JEV_SRC_1\n" in state:
                a_block = state.split("Translation A:\n", 1)[1].split("\n\nTranslation B:", 1)[0]
                choice = "A" if "JEV_PIVOT_1" in a_block else "B"
                conf, probs = 0.90, {"A": 0.05, "B": 0.90, "TIE": 0.03, "REVIEW": 0.02}
            elif "JEV_SRC_2\n" in state:
                choice = "TIE"
                conf, probs = 0.50, {"A": 0.20, "B": 0.20, "TIE": 0.50, "REVIEW": 0.10}
            else:
                choice = "REVIEW"
                conf, probs = 0.35, {"A": 0.20, "B": 0.20, "TIE": 0.10, "REVIEW": 0.50}
            return 200, json.dumps({
                "model": "jev-1.14.0",
                "answers": {
                    "verdict": {
                        "type": "choice",
                        "choice": choice,
                        "probabilities": probs,
                        "confidence": conf,
                    }
                },
                "usage": {"input_tokens": 120, "output_tokens": 12},
            })

        # Baseline LLM agrees on 0 (direct) and 1 (pivot), decides TIE on 2, and decides direct on 3.
        def baseline_responder(sys_p, usr_p, idx):
            if "JEV_SRC_0\n" in usr_p:
                a_block = usr_p.split("Translation A:\n", 1)[1].split("\n\nTranslation B:", 1)[0]
                return {"label": "A" if "JEV_DIRECT_0" in a_block else "B", "reason": "direct"}
            if "JEV_SRC_1\n" in usr_p:
                a_block = usr_p.split("Translation A:\n", 1)[1].split("\n\nTranslation B:", 1)[0]
                return {"label": "A" if "JEV_PIVOT_1" in a_block else "B", "reason": "pivot"}
            if "JEV_SRC_2\n" in usr_p:
                return {"label": "TIE", "reason": "equal"}
            a_block = usr_p.split("Translation A:\n", 1)[1].split("\n\nTranslation B:", 1)[0]
            return {"label": "A" if "JEV_DIRECT_3" in a_block else "B", "reason": "direct"}

        with tempfile.TemporaryDirectory() as priv_tmp, tempfile.TemporaryDirectory() as pub_tmp:
            priv_dir = Path(priv_tmp) / "jev-priv"
            pub_dir = Path(pub_tmp) / "03-judging"

            # First run baseline LLM three-round pipeline.
            run_three_round_evaluation(
                records=rows,
                direction=FORWARD,
                provider=MockJudgeProvider(responder=baseline_responder),
                private_output_dir=priv_dir,
                public_output_dir=pub_dir,
                public_allowed_root=pub_dir,
                seed=42,
                input_sha256="e" * 64,
            )
            baseline_journal = priv_dir / "forward-judgments.jsonl"

            # Dry run Jev makes 0 calls and reports TYPESAFE_API_KEY.
            dry = run_jev_evaluation(
                records=rows,
                direction=FORWARD,
                private_output_dir=priv_dir,
                public_output_dir=pub_dir,
                public_allowed_root=pub_dir,
                seed=42,
                dry_run=True,
            )
            self.assertTrue(dry["dry_run"])
            self.assertEqual(dry["planned_api_calls"], 12)
            self.assertEqual(dry["required_env_var"], "TYPESAFE_API_KEY")

            # Run Jev evaluation with threshold=0.65 and compare with baseline.
            with patch.dict(os.environ, {"TYPESAFE_API_KEY": "jev-test-secret"}, clear=False):
                summary = run_jev_evaluation(
                    records=rows,
                    direction=FORWARD,
                    private_output_dir=priv_dir,
                    public_output_dir=pub_dir,
                    public_allowed_root=pub_dir,
                    review_confidence_threshold=0.65,
                    seed=42,
                    input_sha256="e" * 64,
                    baseline_journal_path=baseline_journal,
                    transport=jev_transport,
                )

            counts = summary["three_round_summary"]["final_label_counts"]
            self.assertEqual(counts, {"direct": 1, "pivot": 1, "TIE": 0, "REVIEW": 2})
            conf = summary["jev_confidence_and_review"]
            self.assertEqual(conf["native_review_round_calls"], 3)
            self.assertEqual(conf["threshold_routed_review_round_calls"], 3)
            self.assertAlmostEqual(conf["confidence_decided_rounds"]["mean"], 0.91, places=6)
            self.assertAlmostEqual(conf["confidence_review_rounds"]["mean"], 0.425, places=6)

            comp = summary["comparison_with_baseline_llm"]
            self.assertEqual(comp["overlapping_item_count"], 4)
            self.assertEqual(comp["baseline_review_rate"], 0.0)
            self.assertEqual(comp["jev_review_rate"], 0.5)
            # On the 2 matched non-REVIEW items (0=direct, 1=pivot), baseline and Jev agree 100% -> kappa = 1.0!
            self.assertEqual(comp["agreement"]["matched_decisions_count"], 2)
            self.assertEqual(comp["agreement"]["excluded_review_count"], 2)
            self.assertEqual(comp["agreement"]["cohens_kappa"], 1.0)

            jev_text = (pub_dir / "jev.json").read_text(encoding="utf-8")
            assert_no_private_leak(json.loads(jev_text))
            for secret in ("JEV_SRC_0", "JEV_DIRECT_0", "JEV_EN_0", "jev-test-secret"):
                self.assertNotIn(secret, jev_text)


if __name__ == "__main__":
    unittest.main()
