"""Offline unit tests for opaque packet preparation, conservative resolution, and stats."""

from __future__ import annotations

import unittest

from src.judging.packet_pipeline import (
    exact_two_sided_sign_test_p,
    resolve_conservative_three_round,
    wilson_ci_95,
)


class PacketPipelineStatsAndResolutionTest(unittest.TestCase):
    def test_wilson_ci_and_sign_test(self):
        ci = wilson_ci_95(379, 658)
        self.assertGreater(ci["low"], 0.53)
        self.assertLess(ci["high"], 0.62)
        self.assertEqual(wilson_ci_95(0, 0), {"low": None, "high": None})

        p_val = exact_two_sided_sign_test_p(379, 279)
        self.assertIsNotNone(p_val)
        self.assertLess(p_val, 0.001)
        self.assertEqual(exact_two_sided_sign_test_p(10, 10), 1.0)
        self.assertIsNone(exact_two_sided_sign_test_p(0, 0))

    def test_conservative_resolution_handles_unanimous_review_and_conflicts(self):
        # 3 identical -> unanimous
        un = resolve_conservative_three_round(
            raw_r1="A", raw_r2="B", raw_r3="A",
            decoded_r1="direct", decoded_r2="direct", decoded_r3="direct",
        )
        self.assertEqual(un["final_label"], "direct")
        self.assertEqual(un["strict_consensus_label"], "direct")
        self.assertTrue(un["flags"]["unanimous"])
        self.assertFalse(un["flags"]["flagged_for_human_review"])

        # 2 matching substantive + 1 REVIEW -> conservative retains majority & flags; strict yields REVIEW
        maj_rev = resolve_conservative_three_round(
            raw_r1="A", raw_r2="B", raw_r3="REVIEW",
            decoded_r1="direct", decoded_r2="direct", decoded_r3="REVIEW",
        )
        self.assertEqual(maj_rev["final_label"], "direct")
        self.assertEqual(maj_rev["strict_consensus_label"], "REVIEW")
        self.assertTrue(maj_rev["flags"]["has_review_vote"])
        self.assertTrue(maj_rev["flags"]["flagged_for_human_review"])

        # Direct vs Pivot conflict -> REVIEW under both policies
        conf = resolve_conservative_three_round(
            raw_r1="A", raw_r2="A", raw_r3="A",
            decoded_r1="direct", decoded_r2="pivot", decoded_r3="direct",
        )
        self.assertEqual(conf["final_label"], "REVIEW")
        self.assertEqual(conf["strict_consensus_label"], "REVIEW")
        self.assertTrue(conf["flags"]["same_slot_bias"])
        self.assertTrue(conf["flags"]["flagged_for_human_review"])


if __name__ == "__main__":
    unittest.main()
