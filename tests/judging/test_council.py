"""Phase 4 offline unit tests for Council of Judges bonus."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.judging.council import (
    CouncilMember,
    aggregate_council_vote,
    parse_judge_spec,
    run_council_evaluation,
)
from src.judging.io_safety import FORWARD, REVERSE, assert_no_private_leak
from src.judging.providers import MockJudgeProvider


def _make_records(n: int = 6) -> list[dict[str, str]]:
    return [
        {
            "id": str(i),
            "source": f"SRC_COUNCIL_{i}",
            "reference": f"REF_COUNCIL_{i}",
            "direct": f"DIRECT_TXT_{i}",
            "pivot_en": f"EN_TXT_{i}",
            "pivot": f"PIVOT_TXT_{i}",
        }
        for i in range(n)
    ]


def _route_preferring_provider(model_name: str, route_by_id: dict[str, str]) -> MockJudgeProvider:
    """Create a stateless mock provider that returns the blind slot for each item's desired route."""

    def responder(system_prompt, user_prompt, call_index):
        for item_id, desired in route_by_id.items():
            if f"SRC_COUNCIL_{item_id}\n" in user_prompt:
                if desired in ("TIE", "REVIEW"):
                    return {"label": desired, "reason": f"{model_name} chose {desired}."}
                a_block = user_prompt.split("Translation A:\n", 1)[1].split("\n\nTranslation B:", 1)[0]
                target_marker = f"DIRECT_TXT_{item_id}" if desired == "direct" else f"PIVOT_TXT_{item_id}"
                label = "A" if target_marker in a_block else "B"
                return {"label": label, "reason": f"{model_name} chose {desired}."}
        raise AssertionError("unmatched prompt")

    return MockJudgeProvider(model=model_name, responder=responder)


class CouncilOfJudgesTest(unittest.TestCase):
    def test_parse_judge_spec_and_majority_aggregation(self):
        self.assertEqual(
            parse_judge_spec("j1=openai:gpt-4o-mini"),
            ("j1", "openai", "gpt-4o-mini"),
        )
        self.assertEqual(
            parse_judge_spec("anthropic:claude-3-5-sonnet"),
            ("anthropic__claude-3-5-sonnet", "anthropic", "claude-3-5-sonnet"),
        )

        # Unanimous
        u = aggregate_council_vote({"j1": "direct", "j2": "direct", "j3": "direct"})
        self.assertEqual(u["majority_label"], "direct")
        self.assertEqual(u["outcome_type"], "unanimous")

        # 2-of-3 majority with dissent
        m = aggregate_council_vote({"j1": "pivot", "j2": "pivot", "j3": "direct"})
        self.assertEqual(m["majority_label"], "pivot")
        self.assertEqual(m["outcome_type"], "majority_with_dissent")
        self.assertEqual(m["dissenting_judges"], ["j3"])

        # 3-way split -> REVIEW
        s = aggregate_council_vote({"j1": "direct", "j2": "pivot", "j3": "TIE"})
        self.assertEqual(s["majority_label"], "REVIEW")
        self.assertEqual(s["outcome_type"], "split_or_abstained")

        # Majority REVIEW abstention -> REVIEW
        r = aggregate_council_vote({"j1": "REVIEW", "j2": "REVIEW", "j3": "direct"})
        self.assertEqual(r["majority_label"], "REVIEW")
        self.assertEqual(r["outcome_type"], "split_or_abstained")

    def test_council_pairwise_kappa_redundancy_detection_dry_run_and_privacy(self):
        records = _make_records(6)
        # Judge 1 and Judge 2 agree 100% (kappa = 1.0 -> redundant pair!).
        # Judge 3 disagrees on item 3 and 4, and returns REVIEW on item 5.
        j1_routes = {"0": "direct", "1": "pivot", "2": "TIE", "3": "direct", "4": "pivot", "5": "direct"}
        j2_routes = dict(j1_routes)
        j3_routes = {"0": "direct", "1": "pivot", "2": "TIE", "3": "pivot", "4": "direct", "5": "REVIEW"}

        with tempfile.TemporaryDirectory() as priv_tmp, tempfile.TemporaryDirectory() as pub_tmp:
            priv_dir = Path(priv_tmp) / "council-priv"
            pub_dir = Path(pub_tmp) / "03-judging"

            # Dry run makes 0 API calls and reports planned calls.
            dry_members = [
                CouncilMember("judge_a", _route_preferring_provider("m1", j1_routes)),
                CouncilMember("judge_b", _route_preferring_provider("m2", j2_routes)),
                CouncilMember("judge_c", _route_preferring_provider("m3", j3_routes)),
            ]
            dry = run_council_evaluation(
                records=records,
                direction=FORWARD,
                members=dry_members,
                private_output_dir=priv_dir,
                public_output_dir=pub_dir,
                public_allowed_root=pub_dir,
                mode="single_blind",
                seed=42,
                dry_run=True,
            )
            self.assertTrue(dry["dry_run"])
            self.assertEqual(dry["planned_api_calls"], 18)
            self.assertEqual(sum(m.provider.call_count for m in dry_members), 0)

            # Live offline mock council run (three_round mode -> 3*6 = 18 calls per judge = 54 calls).
            members = [
                CouncilMember("judge_a", _route_preferring_provider("m1", j1_routes)),
                CouncilMember("judge_b", _route_preferring_provider("m2", j2_routes)),
                CouncilMember("judge_c", _route_preferring_provider("m3", j3_routes)),
            ]
            summary = run_council_evaluation(
                records=records,
                direction=FORWARD,
                members=members,
                private_output_dir=priv_dir,
                public_output_dir=pub_dir,
                public_allowed_root=pub_dir,
                mode="three_round",
                seed=42,
                input_sha256="c" * 64,
            )
            self.assertEqual(all(m.provider.call_count == 18 for m in members), True)
            self.assertEqual(
                summary["majority_decision_counts"],
                {"direct": 3, "pivot": 2, "TIE": 1, "REVIEW": 0},
            )
            self.assertEqual(summary["agreement_patterns"]["unanimous_count"], 3)
            self.assertEqual(summary["agreement_patterns"]["majority_with_dissent_count"], 3)
            self.assertEqual(summary["agreement_patterns"]["disagreement_ids"], ["3", "4", "5"])

            # Pairwise Kappa: judge_a vs judge_b must be 1.0!
            ab_kappa = summary["pairwise_cohens_kappa"]["judge_a__vs__judge_b"]
            self.assertEqual(ab_kappa["cohens_kappa"], 1.0)
            self.assertEqual(ab_kappa["observed_agreement"], 1.0)

            # Redundancy detection: judge_a & judge_b flagged as high-agreement pair;
            # removing judge_c causes 0 flips (judge_a & judge_b still form 2/2 majority),
            # whereas judge_a & judge_b are in a high-agreement pair and have flips when removed?
            # Wait: with 3 judges where j1==j2: removing j1 leaves {j2, j3} -> items 3,4,5 split -> flips > 0!
            # Check exact redundancy fields:
            redundancy = summary["redundancy_analysis"]
            self.assertEqual(len(redundancy["high_agreement_pairs"]), 1)
            self.assertEqual(redundancy["high_agreement_pairs"][0]["pair"], "judge_a__vs__judge_b")
            self.assertEqual(redundancy["leave_one_out_impact"]["judge_c"]["flips_without_judge"], 0)

            # Test 4-judge council where 3 identical judges + 1 distinct -> identical judges have 0 leave-one-out flips AND high agreement -> flagged as potentially_redundant_judges!
            priv_dir_4 = Path(priv_tmp) / "council-priv-4"
            members_4 = [
                CouncilMember("j1", _route_preferring_provider("m1", j1_routes)),
                CouncilMember("j2", _route_preferring_provider("m2", j1_routes)),
                CouncilMember("j3", _route_preferring_provider("m3", j1_routes)),
                CouncilMember("j4", _route_preferring_provider("m4", j3_routes)),
            ]
            summary_4 = run_council_evaluation(
                records=records,
                direction=REVERSE,
                members=members_4,
                private_output_dir=priv_dir_4,
                public_output_dir=pub_dir,
                public_allowed_root=pub_dir,
                mode="single_blind",
                seed=42,
                input_sha256="d" * 64,
            )
            redundant_ids = {
                item["judge_id"]
                for item in summary_4["redundancy_analysis"]["potentially_redundant_judges"]
            }
            self.assertEqual(redundant_ids, {"j1", "j2", "j3"})

            # Verify both directions exist in council.json and zero private text leaked.
            council_text = (pub_dir / "council.json").read_text(encoding="utf-8")
            council_data = json.loads(council_text)
            assert_no_private_leak(council_data)
            self.assertIn(FORWARD, council_data["directions"])
            self.assertIn(REVERSE, council_data["directions"])
            for marker in ("SRC_COUNCIL_0", "DIRECT_TXT_0", "PIVOT_TXT_0", "EN_TXT_0"):
                self.assertNotIn(marker, council_text)


if __name__ == "__main__":
    unittest.main()
