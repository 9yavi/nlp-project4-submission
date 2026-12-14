"""Step 4 end-to-end offline integration test of the complete M3 pipeline.

All fixtures and outputs in this test are strictly SYNTHETIC and written to
temporary directories only. Never touches results/03-judging/ or live APIs.
"""

from __future__ import annotations

import csv
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.judging.blinding import build_blind_assignments, load_blind_key
from src.judging.council import CouncilMember, run_council_evaluation
from src.judging.human_eval import export_blind_worksheets, import_human_worksheets
from src.judging.io_safety import (
    DEFAULT_MANIFEST,
    FORWARD,
    PUBLIC_OUTPUT_ROOT,
    REVERSE,
    assert_no_private_leak,
    load_frozen_manifest,
    sha256_file,
    validate_paired_directions,
)
from src.judging.jev_bonus import run_jev_evaluation
from src.judging.kappa import (
    _load_ai_decisions_by_id,
    calibrate_direction,
    write_calibration_report,
)
from src.judging.providers import MockJudgeProvider
from src.judging.three_round import run_three_round_evaluation


def _synthetic_paired_dataset(ids: list[str]) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    fwd: list[dict[str, str]] = []
    rev: list[dict[str, str]] = []
    for item_id in ids:
        uz = f"SYNTHETIC_UZ_SOURCE_{item_id}"
        kk = f"SYNTHETIC_KK_REF_{item_id}"
        fwd.append({
            "id": item_id,
            "source": uz,
            "reference": kk,
            "direct": f"SYNTHETIC_FWD_DIRECT_{item_id}",
            "pivot_en": f"SYNTHETIC_FWD_EN_{item_id}",
            "pivot": f"SYNTHETIC_FWD_PIVOT_{item_id}",
        })
        rev.append({
            "id": item_id,
            "source": kk,
            "reference": uz,
            "direct": f"SYNTHETIC_REV_DIRECT_{item_id}",
            "pivot_en": f"SYNTHETIC_REV_EN_{item_id}",
            "pivot": f"SYNTHETIC_REV_PIVOT_{item_id}",
        })
    return fwd, rev


def _route_mock(name: str, route_by_id: dict[str, str], *, is_reverse: bool) -> MockJudgeProvider:
    tag = "REV" if is_reverse else "FWD"
    src_prefix = "SYNTHETIC_KK_REF_" if is_reverse else "SYNTHETIC_UZ_SOURCE_"

    def responder(sys_p, usr_p, call_index):
        for item_id, desired in route_by_id.items():
            if f"{src_prefix}{item_id}\n" in usr_p:
                if desired in ("TIE", "REVIEW"):
                    return {"label": desired, "confidence": "high", "reason": f"SYNTHETIC {name}"}
                a_block = usr_p.split("Translation A:\n", 1)[1].split("\n\nTranslation B:", 1)[0]
                marker = (
                    f"SYNTHETIC_{tag}_DIRECT_{item_id}"
                    if desired == "direct"
                    else f"SYNTHETIC_{tag}_PIVOT_{item_id}"
                )
                return {
                    "label": "A" if marker in a_block else "B",
                    "confidence": "high",
                    "reason": f"SYNTHETIC {name}",
                }
        raise AssertionError(f"{name}: unmatched prompt")

    return MockJudgeProvider(model=f"SYNTHETIC-{name}", responder=responder)


def _jev_mock_transport(route_by_id: dict[str, str], *, is_reverse: bool):
    tag = "REV" if is_reverse else "FWD"
    src_prefix = "SYNTHETIC_KK_REF_" if is_reverse else "SYNTHETIC_UZ_SOURCE_"

    def transport(url, headers, payload, timeout):
        state = payload["state"]
        for item_id, desired in route_by_id.items():
            if f"{src_prefix}{item_id}\n" in state:
                if desired in ("TIE", "REVIEW"):
                    choice = desired
                else:
                    a_block = state.split("Translation A:\n", 1)[1].split("\n\nTranslation B:", 1)[0]
                    marker = (
                        f"SYNTHETIC_{tag}_DIRECT_{item_id}"
                        if desired == "direct"
                        else f"SYNTHETIC_{tag}_PIVOT_{item_id}"
                    )
                    choice = "A" if marker in a_block else "B"
                return 200, json.dumps({
                    "model": "SYNTHETIC-jev-1.14.0",
                    "answers": {
                        "verdict": {
                            "type": "choice",
                            "choice": choice,
                            "probabilities": {"A": 0.7, "B": 0.1, "TIE": 0.1, "REVIEW": 0.1},
                            "confidence": 0.85,
                        }
                    },
                })
        raise AssertionError("unmatched Jev state")

    return transport


class FullM3PipelineIntegrationTest(unittest.TestCase):
    def test_complete_end_to_end_synthetic_workflow_both_directions(self):
        # Verify frozen manifest has exact 1,012 unique IDs.
        manifest, manifest_sha = load_frozen_manifest(DEFAULT_MANIFEST)
        self.assertEqual(len(manifest["ids"]), 1012)
        self.assertEqual(len(set(manifest["ids"])), 1012)

        sample_ids = manifest["ids"][:6]
        fwd_rows, rev_rows = _synthetic_paired_dataset(sample_ids)
        validate_paired_directions(fwd_rows, rev_rows)

        # 1) Verify deterministic blind assignment reproducibility with seed 42.
        self.assertEqual(
            build_blind_assignments(FORWARD, sample_ids, seed=42),
            build_blind_assignments(FORWARD, sample_ids, seed=42),
        )
        self.assertEqual(
            build_blind_assignments(REVERSE, sample_ids, seed=42),
            build_blind_assignments(REVERSE, sample_ids, seed=42),
        )

        ai_routes = {"0": "direct", "1": "pivot", "2": "TIE", "3": "direct", "4": "pivot", "5": "REVIEW"}
        alt_routes = {"0": "direct", "1": "pivot", "2": "TIE", "3": "pivot", "4": "pivot", "5": "direct"}
        human1_routes = {"0": "direct", "1": "pivot", "2": "TIE", "3": "pivot", "4": "pivot", "5": "direct"}
        human2_routes = {"0": "direct", "1": "pivot", "2": "TIE", "3": "pivot", "4": "direct", "5": "direct"}

        with tempfile.TemporaryDirectory() as priv_tmp, tempfile.TemporaryDirectory() as pub_tmp:
            priv_root = Path(priv_tmp) / "SYNTHETIC-private"
            pub_root = Path(pub_tmp) / "SYNTHETIC-03-judging"

            for direction, slug, rows, is_rev in (
                (FORWARD, "forward", fwd_rows, False),
                (REVERSE, "reverse", rev_rows, True),
            ):
                dir_priv = priv_root / slug

                # 2) Three-round AI judging with mock provider.
                run_three_round_evaluation(
                    records=rows,
                    direction=direction,
                    provider=_route_mock("baseline", ai_routes, is_reverse=is_rev),
                    private_output_dir=dir_priv / "three-round",
                    public_output_dir=pub_root,
                    public_allowed_root=pub_root,
                    seed=42,
                    input_sha256="1" * 64,
                    manifest_sha256=manifest_sha,
                    evidence_status="SYNTHETIC_INTEGRATION_TEST",
                )
                ai_journal = dir_priv / "three-round" / f"{slug}-judgments.jsonl"
                master_key = dir_priv / "three-round" / f"{slug}-blind-key.json"

                # 3) Council of Judges with 3 independent mock providers.
                run_council_evaluation(
                    records=rows,
                    direction=direction,
                    members=[
                        CouncilMember("j1", _route_mock("c1", ai_routes, is_reverse=is_rev)),
                        CouncilMember("j2", _route_mock("c2", ai_routes, is_reverse=is_rev)),
                        CouncilMember("j3", _route_mock("c3", alt_routes, is_reverse=is_rev)),
                    ],
                    private_output_dir=dir_priv / "council",
                    public_output_dir=pub_root,
                    public_allowed_root=pub_root,
                    mode="three_round",
                    seed=42,
                    input_sha256="1" * 64,
                    manifest_sha256=manifest_sha,
                    evidence_status="SYNTHETIC_INTEGRATION_TEST",
                )
                council_merged = dir_priv / "council" / f"{slug}-council-merged.jsonl"

                # 4) Jev / TypeSafe AI mock evaluation compared against baseline journal.
                with patch.dict(os.environ, {"TYPESAFE_API_KEY": "SYNTHETIC-SECRET-KEY"}, clear=False):
                    jev_out = run_jev_evaluation(
                        records=rows,
                        direction=direction,
                        private_output_dir=dir_priv / "jev",
                        public_output_dir=pub_root,
                        public_allowed_root=pub_root,
                        seed=42,
                        input_sha256="1" * 64,
                        manifest_sha256=manifest_sha,
                        baseline_journal_path=ai_journal,
                        evidence_status="SYNTHETIC_INTEGRATION_TEST",
                        transport=_jev_mock_transport(alt_routes, is_reverse=is_rev),
                    )
                self.assertEqual(jev_out["bonus_status"], "offline_tests_passed")
                self.assertEqual(jev_out["comparison_with_baseline_llm"]["overlapping_item_count"], 6)
                jev_journal = dir_priv / "jev" / f"{slug}-jev-judgments.jsonl"

                # 5) Export blind human worksheets and import clearly labelled SYNTHETIC annotations.
                exported = export_blind_worksheets(
                    records=rows,
                    direction=direction,
                    private_output_dir=dir_priv / "human",
                    blind_key_path=master_key,
                    formats=("csv",),
                )
                key_mappings = load_blind_key(master_key)["mappings"]
                orig_csv = Path(exported["worksheets"]["csv"])
                with orig_csv.open("r", encoding="utf-8", newline="") as handle:
                    orig_rows = list(csv.DictReader(handle))

                def _write_synthetic_reviewer_csv(dest: Path, route_map: dict[str, str]) -> Path:
                    with dest.open("w", encoding="utf-8", newline="") as f:
                        writer = csv.DictWriter(f, fieldnames=list(orig_rows[0].keys()), lineterminator="\n")
                        writer.writeheader()
                        for r in orig_rows:
                            desired = route_map[r["id"]]
                            if desired in ("TIE", "REVIEW"):
                                blind_lbl = desired
                            else:
                                blind_lbl = "A" if key_mappings[r["id"]]["A"] == desired else "B"
                            writer.writerow({**r, "human_label": blind_lbl, "notes": "SYNTHETIC test label"})
                    return dest

                rev1_csv = _write_synthetic_reviewer_csv(dir_priv / "human" / "SYNTHETIC-r1.csv", human1_routes)
                rev2_csv = _write_synthetic_reviewer_csv(dir_priv / "human" / "SYNTHETIC-r2.csv", human2_routes)
                imp = import_human_worksheets(
                    worksheet_paths=[rev1_csv, rev2_csv],
                    blind_key_path=master_key,
                    direction=direction,
                    private_output_dir=dir_priv / "human",
                    reviewer_ids=["SYNTHETIC_bilingual_1", "SYNTHETIC_bilingual_2"],
                )
                decoded_human_path = Path(imp["decoded_path"])
                decoded_human = json.loads(decoded_human_path.read_text(encoding="utf-8"))

                # 6) Verify kappa.py loads Baseline, Council Merged, AND Jev journals cleanly!
                ai_decisions = _load_ai_decisions_by_id(ai_journal, direction)
                council_decisions = _load_ai_decisions_by_id(council_merged, direction)
                jev_decisions = _load_ai_decisions_by_id(jev_journal, direction)
                self.assertEqual(len(ai_decisions), 6)
                self.assertEqual(len(council_decisions), 6)
                self.assertEqual(len(jev_decisions), 6)

                cal = calibrate_direction(
                    direction=direction,
                    ai_decisions_by_id=ai_decisions,
                    human_decisions_by_id=decoded_human["consensus_decisions"],
                    per_reviewer_decisions=decoded_human["per_reviewer_decisions"],
                    evidence_status="SYNTHETIC_INTEGRATION_TEST",
                    provenance={
                        "ai_journal_sha256": sha256_file(ai_journal),
                        "human_decoded_sha256": sha256_file(decoded_human_path),
                        "blind_key_sha256": decoded_human["blind_key_sha256"],
                    },
                )
                self.assertIn("SYNTHETIC_bilingual_1__vs__SYNTHETIC_bilingual_2", cal["inter_reviewer_agreement"])
                self.assertIsNotNone(cal["ai_vs_human"]["cohens_kappa"])
                write_calibration_report(cal, public_output_dir=pub_root, public_allowed_root=pub_root)

            # 7) Verify all 4 generated SYNTHETIC public aggregate reports: both directions, zero leaks!
            for pub_name in ("judgments.json", "council.json", "jev.json", "calibration.json"):
                pub_file = pub_root / pub_name
                self.assertTrue(pub_file.is_file(), f"missing {pub_name}")
                raw = pub_file.read_text(encoding="utf-8")
                data = json.loads(raw)
                assert_no_private_leak(data)
                self.assertIn(FORWARD, data["directions"])
                self.assertIn(REVERSE, data["directions"])
                for dir_key in (FORWARD, REVERSE):
                    self.assertEqual(data["directions"][dir_key]["evidence_status"], "SYNTHETIC_INTEGRATION_TEST")
                for secret_token in (
                    "SYNTHETIC_UZ_SOURCE_",
                    "SYNTHETIC_KK_REF_",
                    "SYNTHETIC_FWD_DIRECT_",
                    "SYNTHETIC_REV_DIRECT_",
                    "SYNTHETIC_FWD_EN_",
                    "SYNTHETIC-SECRET-KEY",
                ):
                    self.assertNotIn(secret_token, raw)

        # Confirm real results/03-judging/*.json were NEVER overwritten by synthetic tests!
        real_judgments = json.loads((PUBLIC_OUTPUT_ROOT / "judgments.json").read_text(encoding="utf-8"))
        self.assertNotEqual(real_judgments["evidence_status"], "SYNTHETIC_INTEGRATION_TEST")
        real_calibration = json.loads((PUBLIC_OUTPUT_ROOT / "calibration.json").read_text(encoding="utf-8"))
        self.assertNotEqual(real_calibration["evidence_status"], "SYNTHETIC_INTEGRATION_TEST")


if __name__ == "__main__":
    unittest.main()
