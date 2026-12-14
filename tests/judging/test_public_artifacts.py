"""Phase 6 public-artifact safety, schema, and provenance verification tests."""

from __future__ import annotations

import json
import unittest

from src.judging.io_safety import (
    FORWARD,
    PUBLIC_OUTPUT_ROOT,
    REVERSE,
    assert_no_private_leak,
)

EXPECTED_JSON_FILES = (
    "judgments.json",
    "calibration.json",
    "council.json",
    "jev.json",
    "pilot-judgments.json",
    "preliminary-forward-251.json",
)


class PublicArtifactsSafetyTest(unittest.TestCase):
    def test_all_checked_in_m3_public_artifacts_exist_and_leak_no_private_data(self):
        self.assertTrue((PUBLIC_OUTPUT_ROOT / "README.md").is_file())
        self.assertTrue((PUBLIC_OUTPUT_ROOT / "protocol.md").is_file())
        self.assertTrue((PUBLIC_OUTPUT_ROOT / "handoff" / "m4-error-handoff.json").is_file())

        for filename in EXPECTED_JSON_FILES:
            path = PUBLIC_OUTPUT_ROOT / filename
            with self.subTest(artifact=filename):
                self.assertTrue(path.is_file(), f"missing {filename}")
                raw = path.read_text(encoding="utf-8")
                data = json.loads(raw)
                self.assertIsInstance(data, dict)
                assert_no_private_leak(data)

                # Must clearly declare evidence_status and keep directions structured.
                self.assertIn("evidence_status", data)
                directions = data.get("directions")
                self.assertIsInstance(directions, dict)
                if filename != "preliminary-forward-251.json":
                    self.assertIn(FORWARD, directions)
                    self.assertIn(REVERSE, directions)

                # Ensure no API key prefixes or fixture text ever leaked.
                for forbidden_token in ("sk-", "hf_", "AIza", "ghp_", "Poyezd soat", "Dilnoza"):
                    self.assertNotIn(forbidden_token, raw)

    def test_held_out_judgments_and_calibration_artifacts_are_complete_and_valid(self):
        judgments = json.loads((PUBLIC_OUTPUT_ROOT / "judgments.json").read_text(encoding="utf-8"))
        self.assertEqual(judgments["evidence_status"], "held_out")
        for direction in (FORWARD, REVERSE):
            entry = judgments["directions"][direction]
            self.assertEqual(entry["counts"]["total_eligible_records"], 1012)
            self.assertEqual(entry["counts"]["total_judged_records"], 1012)
            self.assertEqual(entry["counts"]["missing_judgments"], 0)
            self.assertEqual(sum(entry["final_label_counts"].values()), 1012)

        calibration = json.loads((PUBLIC_OUTPUT_ROOT / "calibration.json").read_text(encoding="utf-8"))
        self.assertEqual(calibration["evidence_status"], "held_out")
        for direction in (FORWARD, REVERSE):
            entry = calibration["directions"][direction]
            human_eval = entry["human_evaluation"]
            self.assertEqual(human_eval["reviewer_count"], 1)
            self.assertEqual(human_eval["reviewer_ids"], ["reviewer_1"])
            self.assertEqual(human_eval["validated_assessments"], 50)
            self.assertEqual(human_eval["validation_errors"], 0)
            self.assertIsNone(entry["inter_reviewer_kappa"])
            self.assertEqual(entry["inter_reviewer_kappa_status"], "not_applicable_single_reviewer")
            self.assertEqual(entry["alignment"]["overlapping_item_count"], 50)
            self.assertIsNotNone(entry["ai_vs_human"]["cohens_kappa"])
            self.assertEqual(entry["ai_vs_human"]["kappa_status"], "defined")


if __name__ == "__main__":
    unittest.main()
