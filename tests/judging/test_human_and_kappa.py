"""Phase 3 offline unit tests for blind human evaluation and Cohen's Kappa."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from src.judging.human_eval import (
    export_blind_worksheets,
    import_human_worksheets,
)
from src.judging.io_safety import FORWARD, REVERSE, assert_no_private_leak
from src.judging.kappa import (
    calibrate_direction,
    compute_cohens_kappa,
    write_calibration_report,
)


def _records(n: int = 5) -> list[dict[str, str]]:
    return [
        {
            "id": str(i),
            "source": f"SRC_{i}",
            "reference": f"REF_{i}",
            "direct": f"DIRECT_CAND_{i}",
            "pivot_en": f"EN_PIVOT_{i}",
            "pivot": f"PIVOT_CAND_{i}",
        }
        for i in range(n)
    ]


class CohensKappaTest(unittest.TestCase):
    def test_exact_hand_calculated_kappa_with_tie_as_decision_and_review_excluded(self):
        # 6 items total:
        # id 0: direct vs direct (agree)
        # id 1: pivot vs pivot (agree)
        # id 2: TIE vs TIE (agree -- TIE is a valid decision!)
        # id 3: direct vs pivot (disagree)
        # id 4: REVIEW vs direct (excluded abstention)
        # id 5: pivot vs REVIEW (excluded abstention)
        #
        # Matched N = 4:
        #   AI counts: direct=2, pivot=1, TIE=1
        #   Human counts: direct=1, pivot=2, TIE=1
        #   p_o = 3 / 4 = 0.75
        #   p_e = (2/4)*(1/4) + (1/4)*(2/4) + (1/4)*(1/4) = 2/16 + 2/16 + 1/16 = 5/16 = 0.3125
        #   kappa = (0.75 - 0.3125) / (1 - 0.3125) = 0.4375 / 0.6875 = 7/11 = 0.636364
        result = compute_cohens_kappa(
            ["direct", "pivot", "TIE", "direct", "REVIEW", "pivot"],
            ["direct", "pivot", "TIE", "pivot", "direct", "REVIEW"],
            item_ids=["0", "1", "2", "3", "4", "5"],
        )
        self.assertEqual(result["total_items"], 6)
        self.assertEqual(result["matched_decisions_count"], 4)
        self.assertEqual(result["excluded_review_count"], 2)
        self.assertEqual(result["review_breakdown"]["ai_review_count"], 1)
        self.assertEqual(result["review_breakdown"]["human_review_count"], 1)
        self.assertEqual(result["review_breakdown"]["both_review_count"], 0)
        self.assertAlmostEqual(result["observed_agreement"], 0.75, places=6)
        self.assertAlmostEqual(result["expected_agreement"], 0.3125, places=6)
        self.assertAlmostEqual(result["cohens_kappa"], round(7 / 11, 6), places=6)
        self.assertEqual(result["kappa_status"], "defined")
        self.assertEqual(result["confusion_matrix"]["counts"]["TIE"]["TIE"], 1)
        self.assertEqual(result["confusion_matrix"]["counts"]["direct"]["pivot"], 1)
        self.assertEqual(result["disagreement_count"], 1)
        self.assertEqual(result["disagreements"][0]["id"], "3")
        self.assertEqual(result["disagreements"][0]["disagreement_type"], "direct_vs_pivot")

    def test_perfect_agreement_returns_kappa_one(self):
        result = compute_cohens_kappa(
            ["direct", "pivot", "TIE", "direct"],
            ["direct", "pivot", "TIE", "direct"],
        )
        self.assertEqual(result["cohens_kappa"], 1.0)
        self.assertEqual(result["disagreement_count"], 0)

    def test_undefined_kappa_when_zero_matched_or_zero_variance(self):
        # All REVIEW -> 0 matched decisions.
        all_rev = compute_cohens_kappa(["REVIEW", "direct"], ["direct", "REVIEW"])
        self.assertIsNone(all_rev["cohens_kappa"])
        self.assertEqual(all_rev["kappa_status"], "undefined_insufficient_decisions")
        self.assertIn("0 matched", all_rev["kappa_explanation"])

        # All matched items identical single class -> p_e = 1.0 -> denominator 0.
        zero_var = compute_cohens_kappa(["direct", "direct", "direct"], ["direct", "direct", "direct"])
        self.assertIsNone(zero_var["cohens_kappa"])
        self.assertEqual(zero_var["kappa_status"], "undefined_zero_variance")
        self.assertEqual(zero_var["observed_agreement"], 1.0)
        self.assertEqual(zero_var["expected_agreement"], 1.0)
        self.assertIn("p_e equals 1.0", zero_var["kappa_explanation"])


class HumanEvaluationWorkflowTest(unittest.TestCase):
    def test_export_blind_worksheets_hides_routes_and_ai_judgments(self):
        rows = _records(4)
        with tempfile.TemporaryDirectory() as tmp:
            priv_dir = Path(tmp) / "private-human"
            summary = export_blind_worksheets(
                records=rows,
                direction=FORWARD,
                private_output_dir=priv_dir,
                seed=42,
                input_sha256="a" * 64,
            )
            self.assertEqual(summary["item_count"], 4)
            csv_path = Path(summary["worksheets"]["csv"])
            jsonl_path = Path(summary["worksheets"]["jsonl"])
            self.assertTrue(csv_path.is_file())
            self.assertTrue(jsonl_path.is_file())

            with csv_path.open("r", encoding="utf-8", newline="") as stream:
                reader = csv.DictReader(stream)
                headers = set(reader.fieldnames or [])
                self.assertEqual(
                    headers,
                    {"direction", "id", "source", "candidate_A", "candidate_B", "human_label", "notes"},
                )
                csv_rows = list(reader)
            self.assertEqual(len(csv_rows), 4)
            # Route labels and reference must never appear as columns.
            self.assertNotIn("direct", headers)
            self.assertNotIn("pivot", headers)
            self.assertNotIn("reference", headers)
            self.assertNotIn("ai_label", headers)

    def test_import_validation_rejects_missing_invalid_duplicate_and_unknown_ids(self):
        rows = _records(3)
        with tempfile.TemporaryDirectory() as tmp:
            priv_dir = Path(tmp) / "private-human"
            exp = export_blind_worksheets(
                records=rows,
                direction=FORWARD,
                private_output_dir=priv_dir,
                seed=42,
            )
            key_path = Path(exp["blind_key_path"])
            csv_path = Path(exp["worksheets"]["csv"])

            # 1) Unfilled human_label rejected.
            with self.assertRaisesRegex(ValueError, "missing human_label"):
                import_human_worksheets(
                    worksheet_paths=[csv_path],
                    blind_key_path=key_path,
                    direction=FORWARD,
                    private_output_dir=priv_dir,
                )

            # 2) Invalid label rejected.
            bad_label = priv_dir / "bad-label.jsonl"
            bad_label.write_text(
                json.dumps({"direction": FORWARD, "id": "0", "human_label": "INVALID"}) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "invalid human_label"):
                import_human_worksheets(
                    worksheet_paths=[bad_label],
                    blind_key_path=key_path,
                    direction=FORWARD,
                    private_output_dir=priv_dir,
                    require_complete=False,
                )

            # 3) Duplicate ID rejected.
            dup = priv_dir / "dup.jsonl"
            dup.write_text(
                json.dumps({"direction": FORWARD, "id": "0", "human_label": "A"}) + "\n"
                + json.dumps({"direction": FORWARD, "id": "0", "human_label": "B"}) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "duplicate ID"):
                import_human_worksheets(
                    worksheet_paths=[dup],
                    blind_key_path=key_path,
                    direction=FORWARD,
                    private_output_dir=priv_dir,
                    require_complete=False,
                )

            # 4) Unknown ID rejected.
            unk = priv_dir / "unk.jsonl"
            unk.write_text(
                json.dumps({"direction": FORWARD, "id": "999", "human_label": "A"}) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "unknown ID"):
                import_human_worksheets(
                    worksheet_paths=[unk],
                    blind_key_path=key_path,
                    direction=FORWARD,
                    private_output_dir=priv_dir,
                    require_complete=False,
                )

    def test_multi_reviewer_import_and_bidirectional_calibration_public_safety(self):
        rows = _records(4)
        with tempfile.TemporaryDirectory() as priv_tmp, tempfile.TemporaryDirectory() as pub_tmp:
            priv_dir = Path(priv_tmp) / "priv"
            pub_dir = Path(pub_tmp) / "03-judging"

            exp = export_blind_worksheets(
                records=rows,
                direction=FORWARD,
                private_output_dir=priv_dir,
                seed=42,
            )
            key_path = Path(exp["blind_key_path"])
            mappings = json.loads(key_path.read_text(encoding="utf-8"))["mappings"]

            # Helper to choose the blind slot corresponding to a target route.
            def slot_for(item_id: str, route: str) -> str:
                if route in ("TIE", "REVIEW"):
                    return route
                return "A" if mappings[item_id]["A"] == route else "B"

            r1_path = priv_dir / "rev1.jsonl"
            r2_path = priv_dir / "rev2.jsonl"
            # Reviewer 1 & 2 agree on ids 0 (direct), 1 (pivot), 2 (TIE); disagree on id 3 (direct vs pivot -> consensus REVIEW).
            r1_labels = {"0": "direct", "1": "pivot", "2": "TIE", "3": "direct"}
            r2_labels = {"0": "direct", "1": "pivot", "2": "TIE", "3": "pivot"}
            r1_path.write_text(
                "\n".join(
                    json.dumps({"direction": FORWARD, "id": k, "human_label": slot_for(k, v), "notes": "ok"})
                    for k, v in r1_labels.items()
                ) + "\n",
                encoding="utf-8",
            )
            r2_path.write_text(
                "\n".join(
                    json.dumps({"direction": FORWARD, "id": k, "human_label": slot_for(k, v), "notes": "ok"})
                    for k, v in r2_labels.items()
                ) + "\n",
                encoding="utf-8",
            )

            imported = import_human_worksheets(
                worksheet_paths=[r1_path, r2_path],
                blind_key_path=key_path,
                direction=FORWARD,
                private_output_dir=priv_dir,
                reviewer_ids=["bilingual_1", "bilingual_2"],
            )
            self.assertEqual(imported["annotated_item_count"], 4)
            self.assertEqual(imported["reviewer_conflict_count"], 1)

            decoded = json.loads(Path(imported["decoded_path"]).read_text(encoding="utf-8"))
            self.assertEqual(
                decoded["consensus_decisions"],
                {"0": "direct", "1": "pivot", "2": "TIE", "3": "REVIEW"},
            )

            # Calibrate forward and reverse separately.
            fwd_report = calibrate_direction(
                direction=FORWARD,
                ai_decisions_by_id={"0": "direct", "1": "pivot", "2": "TIE", "3": "direct"},
                human_decisions_by_id=decoded["consensus_decisions"],
                per_reviewer_decisions=decoded["per_reviewer_decisions"],
            )
            self.assertEqual(fwd_report["ai_vs_human"]["matched_decisions_count"], 3)
            self.assertEqual(fwd_report["ai_vs_human"]["excluded_review_count"], 1)
            self.assertEqual(fwd_report["ai_vs_human"]["cohens_kappa"], 1.0)
            self.assertIn("bilingual_1__vs__bilingual_2", fwd_report["inter_reviewer_agreement"])

            rev_report = calibrate_direction(
                direction=REVERSE,
                ai_decisions_by_id={"0": "direct", "1": "direct", "2": "pivot", "3": "TIE"},
                human_decisions_by_id={"0": "direct", "1": "pivot", "2": "pivot", "3": "TIE"},
            )
            self.assertEqual(rev_report["ai_vs_human"]["disagreement_count"], 1)
            self.assertEqual(rev_report["ai_vs_human"]["disagreements"][0]["id"], "1")

            out_path = write_calibration_report(
                fwd_report, public_output_dir=pub_dir, public_allowed_root=pub_dir
            )
            write_calibration_report(
                rev_report, public_output_dir=pub_dir, public_allowed_root=pub_dir
            )
            public_data = json.loads(out_path.read_text(encoding="utf-8"))
            assert_no_private_leak(public_data)
            self.assertIn(FORWARD, public_data["directions"])
            self.assertIn(REVERSE, public_data["directions"])
            public_raw = out_path.read_text(encoding="utf-8")
            self.assertNotIn("SRC_0", public_raw)
            self.assertNotIn("DIRECT_CAND_0", public_raw)


if __name__ == "__main__":
    unittest.main()
