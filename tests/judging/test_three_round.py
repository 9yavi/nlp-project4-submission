"""Phase 2 offline unit tests for three-round blind AI judging."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from src.judging.io_safety import (
    FORWARD,
    REVERSE,
    ROOT,
    read_translation_records,
)
from src.judging.providers import MockJudgeProvider
from src.judging.three_round import (
    judge_single_item,
    main,
    resolve_three_round_votes,
    run_three_round_evaluation,
)

FIXTURE_PATH = ROOT / "tests" / "fixtures" / "translations.jsonl"


def _sample_record(item_id: str = "0") -> dict[str, str]:
    return {
        "id": item_id,
        "source": f"SRC_UNIQUE_{item_id}",
        "reference": f"REF_UNIQUE_{item_id}",
        "direct": f"DIRECT_UNIQUE_{item_id}",
        "pivot_en": f"EN_INTERMEDIATE_{item_id}",
        "pivot": f"PIVOT_UNIQUE_{item_id}",
    }


class ThreeRoundResolutionTest(unittest.TestCase):
    def test_consistent_route_preference_has_no_bias_or_conflict(self):
        # Round 1 picked A (=direct), Round 2 picked B (=direct after swap), Round 3 picked A (=direct).
        res = resolve_three_round_votes(
            raw_r1="A",
            raw_r2="B",
            raw_r3="A",
            decoded_r1="direct",
            decoded_r2="direct",
            decoded_r3="direct",
        )
        self.assertEqual(res["blind_consensus_label"], "direct")
        self.assertEqual(res["final_label"], "direct")
        self.assertTrue(res["flags"]["r1_r2_consistent"])
        self.assertFalse(res["flags"]["same_slot_bias"])
        self.assertFalse(res["flags"]["r3_conflict"])
        self.assertFalse(res["flags"]["flagged_for_human_review"])

    def test_same_slot_position_bias_is_detected_and_flagged(self):
        # Always picked slot A even after A/B swap -> decoded flipped direct -> pivot.
        res = resolve_three_round_votes(
            raw_r1="A",
            raw_r2="A",
            raw_r3="A",
            decoded_r1="direct",
            decoded_r2="pivot",
            decoded_r3="direct",
        )
        self.assertEqual(res["blind_consensus_label"], "REVIEW")
        self.assertEqual(res["final_label"], "REVIEW")
        self.assertTrue(res["flags"]["r1_r2_conflict"])
        self.assertTrue(res["flags"]["same_slot_bias"])
        self.assertTrue(res["flags"]["slot_a_bias"])
        self.assertFalse(res["flags"]["slot_b_bias"])
        self.assertTrue(res["flags"]["flagged_for_human_review"])

    def test_r3_reference_conflict_flags_human_review_under_both_policies(self):
        strict = resolve_three_round_votes(
            raw_r1="B",
            raw_r2="A",
            raw_r3="A",
            decoded_r1="pivot",
            decoded_r2="pivot",
            decoded_r3="direct",
            policy="strict_consensus",
        )
        self.assertEqual(strict["blind_consensus_label"], "pivot")
        self.assertEqual(strict["final_label"], "REVIEW")
        self.assertTrue(strict["flags"]["r1_r2_consistent"])
        self.assertTrue(strict["flags"]["r3_conflict"])
        self.assertTrue(strict["flags"]["r3_changed_from_blind_consensus"])
        self.assertTrue(strict["flags"]["flagged_for_human_review"])

        majority = resolve_three_round_votes(
            raw_r1="B",
            raw_r2="A",
            raw_r3="A",
            decoded_r1="pivot",
            decoded_r2="pivot",
            decoded_r3="direct",
            policy="majority_decided",
        )
        self.assertEqual(majority["final_label"], "pivot")
        self.assertTrue(majority["flags"]["r3_conflict"])
        self.assertTrue(majority["flags"]["flagged_for_human_review"])

    def test_review_vote_always_flags_and_abstains(self):
        for policy in ("strict_consensus", "majority_decided"):
            with self.subTest(policy=policy):
                res = resolve_three_round_votes(
                    raw_r1="A",
                    raw_r2="B",
                    raw_r3="REVIEW",
                    decoded_r1="direct",
                    decoded_r2="direct",
                    decoded_r3="REVIEW",
                    policy=policy,
                )
                self.assertEqual(res["final_label"], "REVIEW")
                self.assertTrue(res["flags"]["has_review_vote"])
                self.assertTrue(res["flags"]["flagged_for_human_review"])


class ThreeRoundPipelineTest(unittest.TestCase):
    def test_judge_single_item_swaps_ab_in_round2_and_reveals_ref_in_round3(self):
        rec = _sample_record("42")
        mapping_r1 = {"A": "pivot", "B": "direct"}

        def content_aware_responder(system_prompt, user_prompt, call_index):
            # Prefer whichever slot holds DIRECT_UNIQUE_42.
            a_section = user_prompt.split("Translation A:\n", 1)[1].split("\n\nTranslation B:", 1)[0]
            label = "A" if "DIRECT_UNIQUE_42" in a_section else "B"
            return {
                "label": label,
                "reason": f"Call {call_index} preferred direct candidate.",
                "source_facts": ["fact-1"],
                "critical_spans": ["span-1"],
            }

        provider = MockJudgeProvider(responder=content_aware_responder)
        result = judge_single_item(
            rec,
            direction=FORWARD,
            mapping_r1=mapping_r1,
            provider=provider,
        )
        self.assertEqual(provider.call_count, 3)

        # Verify Round 1 and Round 2 swapped A/B and hid reference; Round 3 revealed reference.
        p1 = provider.calls[0]["user_prompt"]
        p2 = provider.calls[1]["user_prompt"]
        p3 = provider.calls[2]["user_prompt"]
        self.assertNotIn("REF_UNIQUE_42", p1)
        self.assertNotIn("REF_UNIQUE_42", p2)
        self.assertIn("REF_UNIQUE_42", p3)
        self.assertIn("Translation A:\nPIVOT_UNIQUE_42", p1)
        self.assertIn("Translation B:\nDIRECT_UNIQUE_42", p1)
        self.assertIn("Translation A:\nDIRECT_UNIQUE_42", p2)
        self.assertIn("Translation B:\nPIVOT_UNIQUE_42", p2)

        # Raw labels flipped B -> A -> B, which decodes consistently to direct -> direct -> direct!
        self.assertEqual(result["raw_votes"]["round_1"]["label"], "B")
        self.assertEqual(result["raw_votes"]["round_2"]["label"], "A")
        self.assertEqual(result["raw_votes"]["round_3"]["label"], "B")
        self.assertEqual(
            result["decoded_votes"],
            {"round_1": "direct", "round_2": "direct", "round_3": "direct"},
        )
        self.assertEqual(result["final_label"], "direct")
        self.assertEqual(result["pivot_en"], "EN_INTERMEDIATE_42")
        self.assertTrue(result["has_pivot_en"])
        self.assertFalse(result["flags"]["flagged_for_human_review"])

    def test_dry_run_resume_privacy_and_bidirectional_summary(self):
        forward_records = [_sample_record("0"), _sample_record("1"), _sample_record("2")]
        reverse_records = [
            {
                "id": r["id"],
                "source": r["reference"],
                "reference": r["source"],
                "direct": r["source"],
                "pivot_en": r["pivot_en"],
                "pivot": r["source"] + "_p",
            }
            for r in forward_records
        ]

        with tempfile.TemporaryDirectory() as priv_tmp, tempfile.TemporaryDirectory() as pub_tmp:
            priv_dir = Path(priv_tmp) / "m3-private"
            pub_dir = Path(pub_tmp) / "03-judging"

            # 1) Dry run makes zero API calls and writes private blind key.
            dry_provider = MockJudgeProvider(default_label="A")
            dry = run_three_round_evaluation(
                records=forward_records,
                direction=FORWARD,
                provider=dry_provider,
                private_output_dir=priv_dir,
                public_output_dir=pub_dir,
                public_allowed_root=pub_dir,
                seed=42,
                input_sha256="a" * 64,
                dry_run=True,
            )
            self.assertTrue(dry["dry_run"])
            self.assertEqual(dry["planned_api_calls"], 9)
            self.assertEqual(dry_provider.call_count, 0)
            self.assertTrue((priv_dir / "forward-blind-key.json").is_file())
            self.assertFalse((pub_dir / "judgments.json").exists())

            # 2) Run full forward with mixed outcomes:
            #    item 0 -> always picks slot A (position bias -> REVIEW)
            #    item 1 -> consistent TIE across all 3 rounds (counts as decision!)
            #    item 2 -> consistent direct across all 3 rounds
            def mixed_responder(system_prompt, user_prompt, call_index):
                if "SRC_UNIQUE_0" in user_prompt:
                    return {"label": "A", "reason": "Slot A preference."}
                if "SRC_UNIQUE_1" in user_prompt:
                    return {"label": "TIE", "reason": "Equivalent quality."}
                a_block = user_prompt.split("Translation A:\n", 1)[1].split("\n\nTranslation B:", 1)[0]
                return {
                    "label": "A" if "DIRECT_UNIQUE_2" in a_block else "B",
                    "reason": "Direct is more accurate.",
                }

            fwd_provider = MockJudgeProvider(responder=mixed_responder)
            fwd_summary = run_three_round_evaluation(
                records=forward_records,
                direction=FORWARD,
                provider=fwd_provider,
                private_output_dir=priv_dir,
                public_output_dir=pub_dir,
                public_allowed_root=pub_dir,
                seed=42,
                input_sha256="a" * 64,
            )
            self.assertEqual(fwd_provider.call_count, 9)
            self.assertEqual(fwd_summary["final_label_counts"], {"direct": 1, "pivot": 0, "TIE": 1, "REVIEW": 1})
            self.assertEqual(fwd_summary["coverage"]["decided_count"], 2)  # direct + TIE
            self.assertEqual(fwd_summary["coverage"]["review_count"], 1)
            self.assertEqual(fwd_summary["position_bias"]["same_slot_bias_count"], 1)
            self.assertEqual(fwd_summary["position_bias"]["slot_a_bias_count"], 1)
            self.assertEqual(fwd_summary["conflicts_and_flags"]["flagged_ids"], ["0"])
            self.assertEqual(fwd_summary["sample"]["pivot_en_available_count"], 3)

            # 3) Resume skips all 3 completed items -> 0 new calls!
            resume_provider = MockJudgeProvider(default_label="B")
            run_three_round_evaluation(
                records=forward_records,
                direction=FORWARD,
                provider=resume_provider,
                private_output_dir=priv_dir,
                public_output_dir=pub_dir,
                public_allowed_root=pub_dir,
                seed=42,
                input_sha256="a" * 64,
                resume=True,
            )
            self.assertEqual(resume_provider.call_count, 0)

            # 4) Partial resume: drop last line from private journal, resume runs ONLY 1 item (3 calls).
            journal = priv_dir / "forward-judgments.jsonl"
            lines = journal.read_text(encoding="utf-8").splitlines()
            journal.write_text("\n".join(lines[:2]) + "\n", encoding="utf-8")
            partial_provider = MockJudgeProvider(responder=mixed_responder)
            run_three_round_evaluation(
                records=forward_records,
                direction=FORWARD,
                provider=partial_provider,
                private_output_dir=priv_dir,
                public_output_dir=pub_dir,
                public_allowed_root=pub_dir,
                seed=42,
                input_sha256="a" * 64,
                resume=True,
            )
            self.assertEqual(partial_provider.call_count, 3)

            # 5) Run reverse into same public dir -> merges both directions cleanly.
            rev_provider = MockJudgeProvider(default_label="TIE")
            run_three_round_evaluation(
                records=reverse_records,
                direction=REVERSE,
                provider=rev_provider,
                private_output_dir=priv_dir,
                public_output_dir=pub_dir,
                public_allowed_root=pub_dir,
                seed=42,
                input_sha256="b" * 64,
            )
            public_text = (pub_dir / "judgments.json").read_text(encoding="utf-8")
            public_data = json.loads(public_text)
            self.assertIn(FORWARD, public_data["directions"])
            self.assertIn(REVERSE, public_data["directions"])

            # Verify zero benchmark text, intermediate text, or hidden mappings leaked publicly!
            for secret_marker in (
                "SRC_UNIQUE_0",
                "REF_UNIQUE_0",
                "DIRECT_UNIQUE_2",
                "PIVOT_UNIQUE_2",
                "EN_INTERMEDIATE_0",
                "hidden_mappings",
                "blind-key",
            ):
                self.assertNotIn(secret_marker, public_text)

    def test_cli_smoke_on_checked_in_fixture(self):
        records, _ = read_translation_records(FIXTURE_PATH)
        self.assertEqual(len(records), 2)
        with tempfile.TemporaryDirectory() as priv_tmp:
            priv_dir = Path(priv_tmp) / "cli-private"
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                main([
                    str(FIXTURE_PATH),
                    "--direction",
                    FORWARD,
                    "--provider",
                    "mock",
                    "--private-output-dir",
                    str(priv_dir),
                    "--dry-run",
                ])
            result = json.loads(stdout.getvalue())
            self.assertTrue(result["dry_run"])
            self.assertEqual(result["sample_size"], 2)
            self.assertEqual(result["planned_api_calls"], 6)


if __name__ == "__main__":
    unittest.main()
