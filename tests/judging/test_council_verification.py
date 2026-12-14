"""Comprehensive offline verification tests for the M3 Council of Judges bonus.

Uses clearly labelled synthetic test fixtures only. Makes zero live API calls.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.judging.council import (
    CouncilMember,
    aggregate_council_vote,
    run_council_evaluation,
)
from src.judging.io_safety import (
    FORWARD,
    REVERSE,
    assert_no_private_leak,
)
from src.judging.providers import MockJudgeProvider


def _synthetic_council_records(n: int = 6, *, reverse: bool = False) -> list[dict[str, str]]:
    tag = "REV" if reverse else "FWD"
    return [
        {
            "id": str(i),
            "source": f"SYNTH_COUNCIL_SRC_{tag}_{i}",
            "reference": f"SYNTH_COUNCIL_REF_{tag}_{i}",
            "direct": f"SYNTH_CAND_X_{tag}_{i}",
            "pivot_en": f"SYNTH_INTERMEDIATE_{tag}_{i}",
            "pivot": f"SYNTH_CAND_Y_{tag}_{i}",
        }
        for i in range(n)
    ]


def _make_judge(
    name: str,
    decisions: dict[str, tuple[str, str]],
    *,
    tag: str = "FWD",
    fail_on_ids: set[str] | None = None,
) -> MockJudgeProvider:
    """Mock judge choosing blind slot matching desired route ('direct'/'pivot'/'TIE'/'REVIEW') + confidence."""
    fail_set = fail_on_ids or set()

    def responder(sys_p, usr_p, call_index):
        for item_id, (desired, conf) in decisions.items():
            if f"SYNTH_COUNCIL_SRC_{tag}_{item_id}\n" in usr_p:
                if item_id in fail_set:
                    raise RuntimeError(f"synthetic outage in {name} on id {item_id}")
                if desired in ("TIE", "REVIEW"):
                    return {"label": desired, "confidence": conf, "reason": f"{name} -> {desired}"}
                a_block = usr_p.split("Translation A:\n", 1)[1].split("\n\nTranslation B:", 1)[0]
                marker = f"SYNTH_CAND_X_{tag}_{item_id}" if desired == "direct" else f"SYNTH_CAND_Y_{tag}_{item_id}"
                slot = "A" if marker in a_block else "B"
                return {"label": slot, "confidence": conf, "reason": f"{name} -> {desired}"}
        raise AssertionError(f"{name}: unmatched synthetic prompt")

    return MockJudgeProvider(model=name, responder=responder)


class CouncilPromptIdentityAndVotingTest(unittest.TestCase):
    def test_all_judges_receive_identical_blind_prompts_with_no_system_identities(self):
        rows = _synthetic_council_records(4)
        decisions = {str(i): ("direct", "high") for i in range(4)}
        p1 = _make_judge("synth_p1", decisions)
        p2 = _make_judge("synth_p2", decisions)
        p3 = _make_judge("synth_p3", decisions)

        with tempfile.TemporaryDirectory() as priv_tmp, tempfile.TemporaryDirectory() as pub_tmp:
            run_council_evaluation(
                records=rows,
                direction=FORWARD,
                members=[
                    CouncilMember("judge_1", p1),
                    CouncilMember("judge_2", p2),
                    CouncilMember("judge_3", p3),
                ],
                private_output_dir=Path(priv_tmp) / "priv",
                public_output_dir=Path(pub_tmp) / "pub",
                public_allowed_root=Path(pub_tmp) / "pub",
                mode="three_round",
                seed=42,
            )

        prompts_1 = [(c["system_prompt"], c["user_prompt"]) for c in p1.calls]
        prompts_2 = [(c["system_prompt"], c["user_prompt"]) for c in p2.calls]
        prompts_3 = [(c["system_prompt"], c["user_prompt"]) for c in p3.calls]
        self.assertEqual(len(prompts_1), 12)
        self.assertEqual(prompts_1, prompts_2)
        self.assertEqual(prompts_1, prompts_3)

        for _, user_p in prompts_1:
            lowered = user_p.lower()
            for leaked in ("direct", "pivot", "nllb", "english"):
                self.assertNotIn(leaked, lowered)

    def test_majority_voting_equal_votes_no_majority_review_and_missing_judges(self):
        # Majority direct / pivot / TIE / unanimous REVIEW
        self.assertEqual(
            aggregate_council_vote({"j1": "direct", "j2": "direct", "j3": "pivot"})["majority_label"],
            "direct",
        )
        self.assertEqual(
            aggregate_council_vote({"j1": "pivot", "j2": "pivot", "j3": "REVIEW"})["majority_label"],
            "pivot",
        )
        self.assertEqual(
            aggregate_council_vote({"j1": "TIE", "j2": "TIE", "j3": "direct"})["majority_label"],
            "TIE",
        )
        all_rev = aggregate_council_vote({"j1": "REVIEW", "j2": "REVIEW", "j3": "REVIEW"})
        self.assertEqual(all_rev["majority_label"], "REVIEW")
        self.assertEqual(all_rev["outcome_type"], "split_or_abstained")
        self.assertFalse(all_rev["has_disagreement"])

        # Equal votes: 2 vs 2 in 4-judge council and 1 vs 1 in 2-judge council -> REVIEW
        eq4 = aggregate_council_vote({"j1": "direct", "j2": "direct", "j3": "pivot", "j4": "pivot"})
        self.assertEqual(eq4["majority_label"], "REVIEW")
        self.assertEqual(eq4["outcome_type"], "split_or_abstained")
        self.assertEqual(eq4["dissenting_judges"], [])

        eq2 = aggregate_council_vote({"j1": "direct", "j2": "pivot"})
        self.assertEqual(eq2["majority_label"], "REVIEW")

        # No majority (3-way split) -> REVIEW
        split3 = aggregate_council_vote({"j1": "direct", "j2": "pivot", "j3": "TIE"})
        self.assertEqual(split3["majority_label"], "REVIEW")
        self.assertTrue(split3["has_disagreement"])

        # Missing judge: 2 of 3 decide direct -> still majority direct, records missing judge.
        miss_ok = aggregate_council_vote(
            {"j1": "direct", "j2": "direct"},
            expected_judge_ids=["j1", "j2", "j3"],
        )
        self.assertEqual(miss_ok["majority_label"], "direct")
        self.assertEqual(miss_ok["outcome_type"], "majority_with_dissent")
        self.assertEqual(miss_ok["missing_or_failed_judges"], ["j3"])

        # Missing 2 of 3 judges: single remaining judge CANNOT claim majority -> REVIEW!
        miss_no_quorum = aggregate_council_vote(
            {"j1": "direct", "j2": None, "j3": None},
            expected_judge_ids=["j1", "j2", "j3"],
        )
        self.assertEqual(miss_no_quorum["majority_label"], "REVIEW")
        self.assertEqual(miss_no_quorum["missing_or_failed_judges"], ["j2", "j3"])


class CouncilFailuresKappaRedundancyAndResumeTest(unittest.TestCase):
    def test_low_confidence_failed_judges_pairwise_kappa_and_3judge_redundancy(self):
        rows = _synthetic_council_records(6)
        # Synthetic scenario across 6 items in single_blind mode:
        # id 0: j1=direct, j2=direct, j3=direct (unanimous direct)
        # id 1: j1=pivot,  j2=pivot,  j3=pivot  (unanimous pivot)
        # id 2: j1=TIE,    j2=TIE,    j3=TIE    (unanimous TIE -> valid decision!)
        # id 3: j1=direct, j2=direct, j3=direct(LOW CONF -> escalated to REVIEW!) -> majority direct
        # id 4: j1=pivot,  j2=pivot,  j3=FAILED (provider outage -> REVIEW under allow_judge_failures) -> majority pivot
        # id 5: j1=REVIEW, j2=REVIEW, j3=direct -> split/abstained REVIEW
        j1_map = {
            "0": ("direct", "high"),
            "1": ("pivot", "high"),
            "2": ("TIE", "high"),
            "3": ("direct", "high"),
            "4": ("pivot", "high"),
            "5": ("REVIEW", "low"),
        }
        j2_map = dict(j1_map)  # Exact clone of j1 -> pairwise kappa = 1.0 -> flagged redundant!
        j3_map = {
            "0": ("direct", "high"),
            "1": ("pivot", "high"),
            "2": ("TIE", "high"),
            "3": ("direct", "low"),   # Low confidence -> escalated to REVIEW!
            "4": ("pivot", "high"),   # Will fail on id 4!
            "5": ("direct", "high"),
        }

        with tempfile.TemporaryDirectory() as priv_tmp, tempfile.TemporaryDirectory() as pub_tmp:
            priv_dir = Path(priv_tmp) / "priv"
            pub_dir = Path(pub_tmp) / "pub"

            # Fail-fast when allow_judge_failures=False (default).
            with self.assertRaisesRegex(RuntimeError, "synthetic outage"):
                run_council_evaluation(
                    records=rows,
                    direction=FORWARD,
                    members=[
                        CouncilMember("j1", _make_judge("m1", j1_map)),
                        CouncilMember("j2", _make_judge("m2", j2_map)),
                        CouncilMember("j3", _make_judge("m3", j3_map, fail_on_ids={"4"})),
                    ],
                    private_output_dir=priv_dir / "failfast",
                    public_output_dir=pub_dir,
                    public_allowed_root=pub_dir,
                    mode="single_blind",
                    seed=42,
                )

            # Graceful degradation when allow_judge_failures=True.
            summary = run_council_evaluation(
                records=rows,
                direction=FORWARD,
                members=[
                    CouncilMember("j1", _make_judge("m1", j1_map)),
                    CouncilMember("j2", _make_judge("m2", j2_map)),
                    CouncilMember("j3", _make_judge("m3", j3_map, fail_on_ids={"4"})),
                ],
                private_output_dir=priv_dir / "graceful",
                public_output_dir=pub_dir,
                public_allowed_root=pub_dir,
                mode="single_blind",
                seed=42,
                allow_judge_failures=True,
                evidence_status="synthetic_verification",
            )

            self.assertEqual(
                summary["majority_decision_counts"],
                {"direct": 2, "pivot": 2, "TIE": 1, "REVIEW": 1},
            )
            self.assertEqual(summary["agreement_patterns"]["items_with_failed_judges_ids"], ["4"])
            j3_meta = [m for m in summary["judges"] if m["judge_id"] == "j3"][0]
            self.assertEqual(j3_meta["failed_item_count"], 1)
            # j3 had 2 REVIEWs: id 3 (low confidence) and id 4 (failed judge).
            self.assertEqual(j3_meta["label_counts"]["REVIEW"], 2)

            # Pairwise Kappa: j1 vs j2 is 1.0 on 5 matched decisions (id 5 excluded as both REVIEW).
            k12 = summary["pairwise_cohens_kappa"]["j1__vs__j2"]
            self.assertEqual(k12["matched_decisions_count"], 5)
            self.assertEqual(k12["excluded_review_count"], 1)
            self.assertEqual(k12["cohens_kappa"], 1.0)

            # Even in a 3-judge council, identical pair j1 & j2 are flagged in potentially_redundant_judges!
            redundant_ids = {
                entry["judge_id"]
                for entry in summary["redundancy_analysis"]["potentially_redundant_judges"]
            }
            self.assertIn("j1", redundant_ids)
            self.assertIn("j2", redundant_ids)

    def test_resumability_corrupted_journals_duplicate_ids_and_both_directions_isolation(self):
        fwd_rows = _synthetic_council_records(4, reverse=False)
        rev_rows = _synthetic_council_records(4, reverse=True)
        fwd_dec = {str(i): ("TIE", "high") for i in range(4)}
        rev_dec = {str(i): ("direct", "high") for i in range(4)}

        with tempfile.TemporaryDirectory() as priv_tmp, tempfile.TemporaryDirectory() as pub_tmp:
            priv_dir = Path(priv_tmp) / "priv"
            pub_dir = Path(pub_tmp) / "pub"

            # Path-traversal judge_id must be rejected.
            with self.assertRaisesRegex(ValueError, "invalid judge_id"):
                run_council_evaluation(
                    records=fwd_rows,
                    direction=FORWARD,
                    members=[
                        CouncilMember("../escape", _make_judge("m1", fwd_dec)),
                        CouncilMember("j2", _make_judge("m2", fwd_dec)),
                    ],
                    private_output_dir=priv_dir,
                    public_output_dir=pub_dir,
                    public_allowed_root=pub_dir,
                )

            # Mid-run interruption on judge_2 item 2 -> judge_1 fully saved, judge_2 items 0..1 saved.
            with self.assertRaisesRegex(RuntimeError, "synthetic outage"):
                run_council_evaluation(
                    records=fwd_rows,
                    direction=FORWARD,
                    members=[
                        CouncilMember("j1", _make_judge("m1", fwd_dec)),
                        CouncilMember("j2", _make_judge("m2", fwd_dec, fail_on_ids={"2"})),
                    ],
                    private_output_dir=priv_dir / "resumable",
                    public_output_dir=pub_dir,
                    public_allowed_root=pub_dir,
                    mode="three_round",
                    seed=42,
                )

            # Resume: j1 makes 0 calls (already done!), j2 makes ONLY 2 items * 3 rounds = 6 calls!
            j1_res = _make_judge("m1", fwd_dec)
            j2_res = _make_judge("m2", fwd_dec)
            run_council_evaluation(
                records=fwd_rows,
                direction=FORWARD,
                members=[CouncilMember("j1", j1_res), CouncilMember("j2", j2_res)],
                private_output_dir=priv_dir / "resumable",
                public_output_dir=pub_dir,
                public_allowed_root=pub_dir,
                mode="three_round",
                seed=42,
                resume=True,
                evidence_status="synthetic_verification",
            )
            self.assertEqual(j1_res.call_count, 0)
            self.assertEqual(j2_res.call_count, 6)

            # Corrupted journal cases: duplicate ID, bad JSON, corrupted Round 2 swap.
            j1_journal = priv_dir / "resumable" / "forward-council-j1.jsonl"
            valid_lines = j1_journal.read_text(encoding="utf-8").splitlines()

            j1_journal.write_text(valid_lines[0] + "\n" + valid_lines[0] + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate ID"):
                run_council_evaluation(
                    records=fwd_rows,
                    direction=FORWARD,
                    members=[
                        CouncilMember("j1", _make_judge("m1", fwd_dec)),
                        CouncilMember("j2", _make_judge("m2", fwd_dec)),
                    ],
                    private_output_dir=priv_dir / "resumable",
                    public_output_dir=pub_dir,
                    public_allowed_root=pub_dir,
                    mode="three_round",
                    seed=42,
                    resume=True,
                )

            j1_journal.write_text("{corrupt json\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "corrupted JSON"):
                run_council_evaluation(
                    records=fwd_rows,
                    direction=FORWARD,
                    members=[
                        CouncilMember("j1", _make_judge("m1", fwd_dec)),
                        CouncilMember("j2", _make_judge("m2", fwd_dec)),
                    ],
                    private_output_dir=priv_dir / "resumable",
                    public_output_dir=pub_dir,
                    public_allowed_root=pub_dir,
                    mode="three_round",
                    seed=42,
                    resume=True,
                )

            bad_swap = json.loads(valid_lines[0])
            bad_swap["hidden_mappings"]["round_2"] = dict(bad_swap["hidden_mappings"]["round_1"])
            j1_journal.write_text(json.dumps(bad_swap) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "corrupted Round 2 swap"):
                run_council_evaluation(
                    records=fwd_rows,
                    direction=FORWARD,
                    members=[
                        CouncilMember("j1", _make_judge("m1", fwd_dec)),
                        CouncilMember("j2", _make_judge("m2", fwd_dec)),
                    ],
                    private_output_dir=priv_dir / "resumable",
                    public_output_dir=pub_dir,
                    public_allowed_root=pub_dir,
                    mode="three_round",
                    seed=42,
                    resume=True,
                )

            # Run Reverse separately into same public dir -> both directions present, zero text leaked.
            run_council_evaluation(
                records=rev_rows,
                direction=REVERSE,
                members=[
                    CouncilMember("j1", _make_judge("m1", rev_dec, tag="REV")),
                    CouncilMember("j2", _make_judge("m2", rev_dec, tag="REV")),
                ],
                private_output_dir=priv_dir / "rev-run",
                public_output_dir=pub_dir,
                public_allowed_root=pub_dir,
                mode="three_round",
                seed=42,
                evidence_status="synthetic_verification",
            )
            pub_text = (pub_dir / "council.json").read_text(encoding="utf-8")
            pub_data = json.loads(pub_text)
            assert_no_private_leak(pub_data)
            self.assertIn(FORWARD, pub_data["directions"])
            self.assertIn(REVERSE, pub_data["directions"])
            for secret in ("SYNTH_COUNCIL_SRC_", "SYNTH_COUNCIL_REF_", "SYNTH_CAND_X_", "SYNTH_CAND_Y_", "SYNTH_INTERMEDIATE_"):
                self.assertNotIn(secret, pub_text)


if __name__ == "__main__":
    unittest.main()
