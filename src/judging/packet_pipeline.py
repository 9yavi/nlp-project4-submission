"""Blinded opaque packet preparation, validation, decoding, and aggregation for isolated 3-round judging."""

from __future__ import annotations

import json
import math
import random
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from .blinding import (
    VALID_RAW_LABELS,
    VALID_ROUTE_LABELS,
    _deterministic_int_seed,
    build_blind_assignments,
    decode_vote,
    swap_mapping,
)
from .io_safety import (
    DEFAULT_MANIFEST,
    DIRECTION_SLUGS,
    DIRECTIONS,
    FORWARD,
    REVERSE,
    ensure_private_directory,
    load_frozen_manifest,
    read_translation_records,
    sha256_file,
    validate_against_manifest,
    validate_paired_directions,
    write_json_safe,
    write_jsonl_safe,
)
from .prompts import PROMPT_VERSION

ISOLATED_PROTOCOL_VERSION = "m3-three-round-isolated-v1"
VALID_CONFIDENCES = ("high", "medium", "low")


def wilson_ci_95(successes: int, total: int) -> dict[str, float | None]:
    """Compute 95% Wilson score confidence interval for a binomial proportion."""
    if total <= 0:
        return {"low": None, "high": None}
    z = 1.959963984540054
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return {
        "low": round(max(0.0, center - margin), 6),
        "high": round(min(1.0, center + margin), 6),
    }


def exact_two_sided_sign_test_p(direct_wins: int, pivot_wins: int) -> float | None:
    """Exact two-sided binomial sign test p-value for direct vs. pivot wins."""
    n = direct_wins + pivot_wins
    if n == 0:
        return None
    k = min(direct_wins, pivot_wins)
    # Sum probabilities in lower tail using log-gamma / math.comb stably.
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0**n)
    return round(min(1.0, 2.0 * tail), 8)


def prepare_isolated_packets(
    *,
    forward_jsonl: Path,
    forward_settings: Path,
    reverse_jsonl: Path,
    reverse_settings: Path,
    private_root: Path,
    manifest_path: Path = DEFAULT_MANIFEST,
    seed: int = 42,
    batch_size: int = 25,
) -> dict[str, Any]:
    """Validate M1/M2 datasets and create strictly blinded opaque batch packets outside Git."""
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")

    safe_root = ensure_private_directory(private_root)
    keys_dir = ensure_private_directory(safe_root / "private-keys")
    packets_root = ensure_private_directory(safe_root / "packets")

    manifest, manifest_sha = load_frozen_manifest(manifest_path)
    fwd_records, fwd_sha = read_translation_records(forward_jsonl)
    rev_records, rev_sha = read_translation_records(reverse_jsonl)

    fwd_settings_obj = json.loads(forward_settings.read_text(encoding="utf-8"))
    rev_settings_obj = json.loads(reverse_settings.read_text(encoding="utf-8"))
    fwd_settings_sha = sha256_file(forward_settings)
    rev_settings_sha = sha256_file(reverse_settings)

    validate_against_manifest(fwd_records, manifest, manifest_sha, fwd_settings_obj, FORWARD, fwd_sha)
    validate_against_manifest(rev_records, manifest, manifest_sha, rev_settings_obj, REVERSE, rev_sha)
    validate_paired_directions(fwd_records, rev_records)

    summary: dict[str, Any] = {
        "protocol_version": ISOLATED_PROTOCOL_VERSION,
        "manifest_sha256_lf": manifest_sha,
        "seed": seed,
        "batch_size": batch_size,
        "directions": {},
    }

    for direction, records, in_sha, set_sha in (
        (FORWARD, fwd_records, fwd_sha, fwd_settings_sha),
        (REVERSE, rev_records, rev_sha, rev_settings_sha),
    ):
        slug = DIRECTION_SLUGS[direction]
        src_lang, tgt_lang = DIRECTIONS[direction]
        frozen_ids = [r["id"] for r in records]
        r1_assignments = build_blind_assignments(direction, frozen_ids, seed)

        # Deterministic shuffled opaque evaluation IDs so ID order leaks nothing.
        shuffled_frozen = list(frozen_ids)
        random.Random(_deterministic_int_seed("opaque-order", direction, seed)).shuffle(shuffled_frozen)
        prefix = "fwd_eval" if slug == "forward" else "rev_eval"
        opaque_to_meta: dict[str, dict[str, Any]] = {}
        frozen_to_opaque: dict[str, str] = {}
        by_id = {r["id"]: r for r in records}

        for idx, fid in enumerate(shuffled_frozen):
            oid = f"{prefix}_{idx:04d}"
            m1 = dict(r1_assignments[fid])
            m2 = swap_mapping(m1)
            m3 = dict(m1)
            frozen_to_opaque[fid] = oid
            opaque_to_meta[oid] = {
                "frozen_id": fid,
                "round_1_mapping": m1,
                "round_2_mapping": m2,
                "round_3_mapping": m3,
            }

        key_payload = {
            "schema_version": 1,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "protocol_version": ISOLATED_PROTOCOL_VERSION,
            "direction": direction,
            "seed": seed,
            "manifest_sha256": manifest_sha,
            "input_sha256": in_sha,
            "settings_sha256": set_sha,
            "item_count": len(records),
            "frozen_to_opaque": frozen_to_opaque,
            "opaque_mappings": opaque_to_meta,
        }
        key_path = write_json_safe(keys_dir / f"{slug}-opaque-blind-key.json", key_payload, private=True)

        round_batch_counts: dict[str, int] = {}
        for round_num in (1, 2, 3):
            r_dir = ensure_private_directory(packets_root / slug / f"round_{round_num}")
            # Independent deterministic packet order per round for extra isolation.
            round_oids = list(opaque_to_meta.keys())
            random.Random(_deterministic_int_seed("round-order", direction, round_num, seed)).shuffle(round_oids)

            items_for_round: list[dict[str, str]] = []
            for oid in round_oids:
                meta = opaque_to_meta[oid]
                rec = by_id[meta["frozen_id"]]
                mapping = meta[f"round_{round_num}_mapping"]
                entry: dict[str, str] = {
                    "evaluation_id": oid,
                    "source_lang": src_lang,
                    "target_lang": tgt_lang,
                    "source": rec["source"],
                    "candidate_A": rec[mapping["A"]],
                    "candidate_B": rec[mapping["B"]],
                }
                if round_num == 3:
                    entry["reference"] = rec["reference"]
                items_for_round.append(entry)

            batches = [
                items_for_round[i : i + batch_size]
                for i in range(0, len(items_for_round), batch_size)
            ]
            for b_idx, batch_items in enumerate(batches):
                write_json_safe(
                    r_dir / f"batch_{b_idx:03d}.json",
                    {
                        "direction": direction,
                        "round": round_num,
                        "batch_index": b_idx,
                        "item_count": len(batch_items),
                        "items": batch_items,
                    },
                    private=True,
                )
            round_batch_counts[f"round_{round_num}"] = len(batches)

        summary["directions"][direction] = {
            "slug": slug,
            "item_count": len(records),
            "input_sha256": in_sha,
            "settings_sha256": set_sha,
            "empty_direct": sum(1 for r in records if not r["direct"].strip()),
            "empty_pivot_en": sum(1 for r in records if not r["pivot_en"].strip()),
            "empty_pivot": sum(1 for r in records if not r["pivot"].strip()),
            "opaque_key_path": str(key_path),
            "batch_counts": round_batch_counts,
        }

    write_json_safe(safe_root / "packet-manifest.json", summary, private=True)
    return summary


def resolve_conservative_three_round(
    *,
    raw_r1: str,
    raw_r2: str,
    raw_r3: str,
    decoded_r1: str,
    decoded_r2: str,
    decoded_r3: str,
    conf_r1: str = "medium",
    conf_r2: str = "medium",
    conf_r3: str = "medium",
) -> dict[str, Any]:
    """Apply both Section 12 conservative policy and strict_consensus transparently."""
    votes = (decoded_r1, decoded_r2, decoded_r3)
    for lbl in votes:
        if lbl not in VALID_ROUTE_LABELS:
            raise ValueError(f"invalid decoded label {lbl!r}")

    has_review_vote = "REVIEW" in votes
    r1_r2_consistent = decoded_r1 == decoded_r2
    r1_r2_conflict = not r1_r2_consistent
    slot_a_bias = raw_r1 == "A" and raw_r2 == "A"
    slot_b_bias = raw_r1 == "B" and raw_r2 == "B"
    same_slot_bias = slot_a_bias or slot_b_bias
    blind_consensus = decoded_r1 if r1_r2_consistent else "REVIEW"
    r3_conflict = decoded_r3 != decoded_r1 or decoded_r3 != decoded_r2
    r3_changed_blind = blind_consensus != "REVIEW" and decoded_r3 != blind_consensus
    any_conflict = len(set(votes)) > 1
    low_conf = any(c == "low" for c in (conf_r1, conf_r2, conf_r3))

    # Strict consensus (baseline repo policy): unanimous non-REVIEW with zero conflicts.
    strict_final = decoded_r1 if (not any_conflict and not has_review_vote) else "REVIEW"

    # Section 12 conservative default:
    # - 3 identical decoded decisions -> unanimous
    # - 2 matching substantive decisions + 1 REVIEW -> retain majority substantive & flag abstention
    # - Conflicting direct vs pivot or R3 preference flip -> REVIEW & flag
    substantive = [v for v in votes if v != "REVIEW"]
    if len(set(votes)) == 1:
        conservative_final = votes[0]
    elif len(substantive) == 2 and substantive[0] == substantive[1]:
        conservative_final = substantive[0]
    else:
        conservative_final = "REVIEW"

    flagged_for_human_review = any_conflict or has_review_vote or low_conf

    return {
        "blind_consensus_label": blind_consensus,
        "final_label": conservative_final,
        "strict_consensus_label": strict_final,
        "final_label_policy": "conservative_default",
        "flags": {
            "unanimous": len(set(votes)) == 1 and not has_review_vote,
            "r1_r2_consistent": r1_r2_consistent,
            "r1_r2_conflict": r1_r2_conflict,
            "same_slot_bias": same_slot_bias,
            "slot_a_bias": slot_a_bias,
            "slot_b_bias": slot_b_bias,
            "r3_conflict": r3_conflict,
            "r3_changed_from_blind_consensus": r3_changed_blind,
            "any_conflict": any_conflict,
            "has_review_vote": has_review_vote,
            "low_confidence_detected": low_conf,
            "flagged_for_human_review": flagged_for_human_review,
        },
    }


def decode_and_aggregate_direction(
    *,
    direction: str,
    private_root: Path,
    translations_jsonl: Path,
    settings_json: Path,
    manifest_path: Path = DEFAULT_MANIFEST,
    evidence_status: str = "held_out",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Decode validated R1/R2/R3 opaque judgments into full private ledger & safe public stats."""
    slug = DIRECTION_SLUGS[direction]
    manifest, manifest_sha = load_frozen_manifest(manifest_path)
    records, input_sha = read_translation_records(translations_jsonl)
    settings_sha = sha256_file(settings_json)
    by_id = {r["id"]: r for r in records}

    key_data = json.loads(
        (private_root / "private-keys" / f"{slug}-opaque-blind-key.json").read_text(encoding="utf-8")
    )
    frozen_to_opaque: dict[str, str] = key_data["frozen_to_opaque"]
    opaque_mappings: dict[str, dict[str, Any]] = key_data["opaque_mappings"]

    # Load all three rounds indexed by opaque evaluation_id
    round_votes: dict[int, dict[str, dict[str, Any]]] = {}
    for rnum in (1, 2, 3):
        r_file = private_root / "judgments" / slug / f"round_{rnum}.jsonl"
        if not r_file.is_file():
            raise FileNotFoundError(f"missing round file: {r_file}")
        rmap: dict[str, dict[str, Any]] = {}
        for ln_no, line in enumerate(r_file.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            row = json.loads(line)
            oid = str(row["evaluation_id"]).strip()
            if oid not in opaque_mappings:
                raise ValueError(f"{r_file}:{ln_no}: unknown evaluation_id {oid!r}")
            if oid in rmap:
                raise ValueError(f"{r_file}:{ln_no}: duplicate evaluation_id {oid!r}")
            lbl = str(row["label"]).strip().upper()
            if lbl not in VALID_RAW_LABELS:
                raise ValueError(f"{r_file}:{ln_no}: invalid label {lbl!r}")
            row["label"] = lbl
            rmap[oid] = row
        round_votes[rnum] = rmap

    ledger: list[dict[str, Any]] = []
    error_cat_counter: Counter[str] = Counter()
    raw_slot_counts = {f"round_{r}": Counter() for r in (1, 2, 3)}
    round_decoded_counts = {f"round_{r}": Counter() for r in (1, 2, 3)}
    judges_seen: set[str] = set()

    for fid in manifest["ids"]:
        oid = frozen_to_opaque[fid]
        meta = opaque_mappings[oid]
        rec = by_id[fid]
        v1 = round_votes[1].get(oid)
        v2 = round_votes[2].get(oid)
        v3 = round_votes[3].get(oid)
        if v1 is None or v2 is None or v3 is None:
            continue

        d1 = decode_vote(v1["label"], meta["round_1_mapping"])
        d2 = decode_vote(v2["label"], meta["round_2_mapping"])
        d3 = decode_vote(v3["label"], meta["round_3_mapping"])

        for rnum, v, dl in ((1, v1, d1), (2, v2, d2), (3, v3, d3)):
            raw_slot_counts[f"round_{rnum}"][v["label"]] += 1
            round_decoded_counts[f"round_{rnum}"][dl] += 1
            if v.get("judge"):
                judges_seen.add(str(v["judge"]))
            for cat in v.get("error_categories") or []:
                if isinstance(cat, str) and cat.strip():
                    error_cat_counter[cat.strip().lower()] += 1

        res = resolve_conservative_three_round(
            raw_r1=v1["label"],
            raw_r2=v2["label"],
            raw_r3=v3["label"],
            decoded_r1=d1,
            decoded_r2=d2,
            decoded_r3=d3,
            conf_r1=str(v1.get("confidence", "medium")).lower(),
            conf_r2=str(v2.get("confidence", "medium")).lower(),
            conf_r3=str(v3.get("confidence", "medium")).lower(),
        )

        ledger.append({
            "schema_version": 1,
            "protocol_version": ISOLATED_PROTOCOL_VERSION,
            "prompt_version": PROMPT_VERSION,
            "direction": direction,
            "id": fid,
            "evaluation_id": oid,
            "pivot_en": rec["pivot_en"],
            "has_pivot_en": bool(rec["pivot_en"].strip()),
            "hidden_mappings": {
                "round_1": meta["round_1_mapping"],
                "round_2": meta["round_2_mapping"],
                "round_3": meta["round_3_mapping"],
            },
            "raw_votes": {
                "round_1": v1,
                "round_2": v2,
                "round_3": v3,
            },
            "decoded_votes": {
                "round_1": d1,
                "round_2": d2,
                "round_3": d3,
            },
            **res,
        })

    # Persist private combined ledger (compatible with src.judging.kappa!)
    out_ledger_dir = ensure_private_directory(private_root / "decoded" / slug)
    write_jsonl_safe(out_ledger_dir / f"{slug}-judgments.jsonl", ledger, private=True)

    total_eligible = len(manifest["ids"])
    total_judged = len(ledger)
    missing = total_eligible - total_judged

    def _counts(vals: Sequence[str]) -> dict[str, int]:
        c = Counter(vals)
        return {lbl: c.get(lbl, 0) for lbl in VALID_ROUTE_LABELS}

    final_counts = _counts([r["final_label"] for r in ledger])
    strict_counts = _counts([r["strict_consensus_label"] for r in ledger])
    blind_counts = _counts([r["blind_consensus_label"] for r in ledger])

    decided = final_counts["direct"] + final_counts["pivot"] + final_counts["TIE"]
    strict_decided = strict_counts["direct"] + strict_counts["pivot"] + strict_counts["TIE"]
    decisive_dp = final_counts["direct"] + final_counts["pivot"]
    strict_dp = strict_counts["direct"] + strict_counts["pivot"]

    r1r2_cons = sum(1 for r in ledger if r["flags"]["r1_r2_consistent"])
    r1r2_conf_ids = [r["id"] for r in ledger if r["flags"]["r1_r2_conflict"]]
    same_slot = sum(1 for r in ledger if r["flags"]["same_slot_bias"])
    slot_a = sum(1 for r in ledger if r["flags"]["slot_a_bias"])
    slot_b = sum(1 for r in ledger if r["flags"]["slot_b_bias"])
    r3_conf_ids = [r["id"] for r in ledger if r["flags"]["r3_conflict"]]
    r3_chg_ids = [r["id"] for r in ledger if r["flags"]["r3_changed_from_blind_consensus"]]
    unanimous_cnt = sum(1 for r in ledger if r["flags"]["unanimous"])
    flagged_ids = [r["id"] for r in ledger if r["flags"]["flagged_for_human_review"]]
    rev_vote_ids = [r["id"] for r in ledger if r["flags"]["has_review_vote"]]

    # Slot A vs Slot B preference rates in blind rounds (R1 + R2)
    r1_a = raw_slot_counts["round_1"].get("A", 0)
    r1_b = raw_slot_counts["round_1"].get("B", 0)
    r2_a = raw_slot_counts["round_2"].get("A", 0)
    r2_b = raw_slot_counts["round_2"].get("B", 0)
    blind_ab_total = (r1_a + r1_b + r2_a + r2_b)

    summary = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "evidence_status": evidence_status,
        "protocol_version": ISOLATED_PROTOCOL_VERSION,
        "direction": direction,
        "provenance": {
            "judging_method": "isolated_fresh_session_llm_workflow_agents",
            "judges": sorted(judges_seen),
            "prompt_version": PROMPT_VERSION,
            "seed": key_data["seed"],
            "primary_final_label_policy": "conservative_default",
            "sensitivity_policy": "strict_consensus",
            "input_sha256": input_sha,
            "manifest_sha256": manifest_sha,
            "settings_sha256": settings_sha,
        },
        "counts": {
            "total_eligible_records": total_eligible,
            "total_judged_records": total_judged,
            "missing_judgments": missing,
            "round_1_judged": len(round_votes[1]),
            "round_2_judged": len(round_votes[2]),
            "round_3_judged": len(round_votes[3]),
        },
        "round_decoded_counts": {
            rk: {lbl: round_decoded_counts[rk].get(lbl, 0) for lbl in VALID_ROUTE_LABELS}
            for rk in ("round_1", "round_2", "round_3")
        },
        "blind_consensus_counts": blind_counts,
        "final_label_counts": final_counts,
        "strict_consensus_counts": strict_counts,
        "coverage_and_rates": {
            "denominator_all_eligible": total_eligible,
            "decided_count": decided,
            "coverage": round(decided / total_eligible, 6) if total_eligible else 0.0,
            "abstention_count": final_counts["REVIEW"],
            "abstention_rate": round(final_counts["REVIEW"] / total_eligible, 6) if total_eligible else 0.0,
            "direct_win_rate_of_eligible": round(final_counts["direct"] / total_eligible, 6) if total_eligible else 0.0,
            "pivot_win_rate_of_eligible": round(final_counts["pivot"] / total_eligible, 6) if total_eligible else 0.0,
            "tie_rate_of_eligible": round(final_counts["TIE"] / total_eligible, 6) if total_eligible else 0.0,
            "direct_win_rate_of_decided": round(final_counts["direct"] / decided, 6) if decided else None,
            "pivot_win_rate_of_decided": round(final_counts["pivot"] / decided, 6) if decided else None,
            "tie_rate_of_decided": round(final_counts["TIE"] / decided, 6) if decided else None,
            "direct_share_of_decisive_dp": round(final_counts["direct"] / decisive_dp, 6) if decisive_dp else None,
            "direct_share_95ci_wilson": wilson_ci_95(final_counts["direct"], decisive_dp),
            "sign_test_direct_vs_pivot_p": exact_two_sided_sign_test_p(final_counts["direct"], final_counts["pivot"]),
            "strict_consensus_decided_count": strict_decided,
            "strict_consensus_coverage": round(strict_decided / total_eligible, 6) if total_eligible else 0.0,
            "strict_consensus_sign_test_p": exact_two_sided_sign_test_p(strict_counts["direct"], strict_counts["pivot"]),
            "strict_consensus_direct_share_of_dp": round(strict_counts["direct"] / strict_dp, 6) if strict_dp else None,
            "tie_handling": "TIE is counted as a valid decision; REVIEW is counted as an abstention.",
        },
        "position_bias": {
            "r1_r2_consistent_count": r1r2_cons,
            "r1_r2_consistency_rate": round(r1r2_cons / total_judged, 6) if total_judged else 0.0,
            "r1_r2_conflict_count": len(r1r2_conf_ids),
            "position_swap_conflict_rate": round(len(r1r2_conf_ids) / total_judged, 6) if total_judged else 0.0,
            "same_slot_bias_count": same_slot,
            "same_slot_bias_rate": round(same_slot / total_judged, 6) if total_judged else 0.0,
            "slot_a_bias_count": slot_a,
            "slot_b_bias_count": slot_b,
            "blind_r1_r2_slot_a_count": r1_a + r2_a,
            "blind_r1_r2_slot_b_count": r1_b + r2_b,
            "a_position_preference_rate": round((r1_a + r2_a) / blind_ab_total, 6) if blind_ab_total else None,
            "b_position_preference_rate": round((r1_b + r2_b) / blind_ab_total, 6) if blind_ab_total else None,
        },
        "conflicts_and_flags": {
            "unanimous_decided_count": unanimous_cnt,
            "non_unanimous_count": total_judged - unanimous_cnt,
            "r3_conflict_count": len(r3_conf_ids),
            "r3_changed_from_blind_consensus_count": len(r3_chg_ids),
            "r3_change_rate": round(len(r3_chg_ids) / total_judged, 6) if total_judged else 0.0,
            "review_vote_item_count": len(rev_vote_ids),
            "flagged_for_human_review_count": len(flagged_ids),
            "r1_r2_conflict_ids": r1r2_conf_ids,
            "r3_changed_ids": r3_chg_ids,
            "flagged_ids": flagged_ids,
        },
        "error_category_counts": dict(error_cat_counter.most_common(30)),
    }
    return ledger, summary
