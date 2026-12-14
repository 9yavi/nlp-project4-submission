"""Cohen's Kappa and per-direction AI-human calibration for M3."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from .blinding import VALID_ROUTE_LABELS
from .io_safety import (
    DIRECTIONS,
    PUBLIC_OUTPUT_ROOT,
    absolute_without_symlinks,
    ensure_public_directory,
    sha256_file,
    write_json_safe,
)

DECISION_LABELS = ("direct", "pivot", "TIE")
ABSTENTION_LABEL = "REVIEW"


def _validate_decoded_label(label: Any, *, field_name: str, item_id: str | None = None) -> str:
    if not isinstance(label, str) or not label.strip():
        loc = f" for ID {item_id!r}" if item_id is not None else ""
        raise ValueError(f"{field_name}{loc} must be a nonempty string")
    raw = label.strip()
    if raw.lower() in ("direct", "pivot"):
        return raw.lower()
    upper = raw.upper()
    if upper in ("TIE", "REVIEW"):
        return upper
    loc = f" for ID {item_id!r}" if item_id is not None else ""
    raise ValueError(
        f"invalid decoded label {label!r} in {field_name}{loc}; expected one of {VALID_ROUTE_LABELS}"
    )


def compute_cohens_kappa(
    rater1_labels: Sequence[str],
    rater2_labels: Sequence[str],
    *,
    item_ids: Sequence[str] | None = None,
    rater1_name: str = "ai",
    rater2_name: str = "human",
) -> dict[str, Any]:
    """Compute Cohen's Kappa with TIE as a decision and REVIEW as an abstention.

    Never silently treats REVIEW as a normal decision. Explicitly reports
    confusion matrix, observed agreement (p_o), expected agreement (p_e),
    matched counts, excluded REVIEW cases, safe disagreement records, and
    clear explanations when Kappa is undefined.
    """
    if len(rater1_labels) != len(rater2_labels):
        raise ValueError(
            f"rater label lists must have equal length ({len(rater1_labels)} != {len(rater2_labels)})"
        )
    total = len(rater1_labels)
    if item_ids is not None:
        if len(item_ids) != total:
            raise ValueError("item_ids length must match rater label length")
        if len(set(item_ids)) != total:
            raise ValueError("item_ids must be unique")
        ids = list(item_ids)
    else:
        ids = [str(i) for i in range(total)]

    matrix: dict[str, dict[str, int]] = {
        r1: {r2: 0 for r2 in DECISION_LABELS} for r1 in DECISION_LABELS
    }
    r1_all_counts: Counter[str] = Counter()
    r2_all_counts: Counter[str] = Counter()

    r1_review_ids: list[str] = []
    r2_review_ids: list[str] = []
    both_review_ids: list[str] = []
    excluded_review_ids: list[str] = []
    matched_pairs: list[tuple[str, str, str]] = []
    disagreements: list[dict[str, str]] = []

    for item_id, raw1, raw2 in zip(ids, rater1_labels, rater2_labels, strict=True):
        l1 = _validate_decoded_label(raw1, field_name=rater1_name, item_id=item_id)
        l2 = _validate_decoded_label(raw2, field_name=rater2_name, item_id=item_id)
        r1_all_counts[l1] += 1
        r2_all_counts[l2] += 1

        is_r1_rev = l1 == ABSTENTION_LABEL
        is_r2_rev = l2 == ABSTENTION_LABEL
        if is_r1_rev:
            r1_review_ids.append(item_id)
        if is_r2_rev:
            r2_review_ids.append(item_id)
        if is_r1_rev and is_r2_rev:
            both_review_ids.append(item_id)
        if is_r1_rev or is_r2_rev:
            excluded_review_ids.append(item_id)
            continue

        matched_pairs.append((item_id, l1, l2))
        matrix[l1][l2] += 1
        if l1 != l2:
            disagreements.append({
                "id": item_id,
                f"{rater1_name}_label": l1,
                f"{rater2_name}_label": l2,
                "disagreement_type": f"{l1}_vs_{l2}",
            })

    matched_count = len(matched_pairs)
    decided_fraction = round(matched_count / total, 6) if total > 0 else 0.0

    if matched_count == 0:
        return {
            "total_items": total,
            "matched_decisions_count": 0,
            "decided_fraction": decided_fraction,
            "excluded_review_count": len(excluded_review_ids),
            "review_breakdown": {
                f"{rater1_name}_review_count": len(r1_review_ids),
                f"{rater2_name}_review_count": len(r2_review_ids),
                "both_review_count": len(both_review_ids),
                "excluded_review_ids": excluded_review_ids,
            },
            "label_counts": {
                rater1_name: {lbl: r1_all_counts.get(lbl, 0) for lbl in VALID_ROUTE_LABELS},
                rater2_name: {lbl: r2_all_counts.get(lbl, 0) for lbl in VALID_ROUTE_LABELS},
            },
            "confusion_matrix": {
                "rows": rater1_name,
                "cols": rater2_name,
                "labels": list(DECISION_LABELS),
                "counts": matrix,
            },
            "observed_agreement": None,
            "expected_agreement": None,
            "cohens_kappa": None,
            "kappa_status": "undefined_insufficient_decisions",
            "kappa_explanation": (
                "Cohen's Kappa is undefined because there are 0 matched non-REVIEW decisions "
                f"(total_items={total}, excluded_review_count={len(excluded_review_ids)})."
            ),
            "tie_handling": "TIE is counted as a valid decision; REVIEW is excluded as an abstention.",
            "disagreement_count": 0,
            "disagreements": [],
        }

    agreements = sum(matrix[label][label] for label in DECISION_LABELS)
    p_o = agreements / matched_count

    p_e = 0.0
    for label in DECISION_LABELS:
        row_total = sum(matrix[label][c] for c in DECISION_LABELS)
        col_total = sum(matrix[r][label] for r in DECISION_LABELS)
        p_e += (row_total / matched_count) * (col_total / matched_count)

    denom = 1.0 - p_e
    if abs(denom) < 1e-12:
        kappa_val = None
        kappa_status = "undefined_zero_variance"
        kappa_explanation = (
            "Cohen's Kappa is undefined because expected agreement p_e equals 1.0 "
            "(all matched decisions fall into a single label category; denominator 1 - p_e = 0)."
        )
    else:
        kappa_val = round((p_o - p_e) / denom, 6)
        kappa_status = "defined"
        kappa_explanation = (
            f"Defined on {matched_count} matched non-REVIEW decisions "
            f"(p_o={p_o:.6f}, p_e={p_e:.6f})."
        )

    return {
        "total_items": total,
        "matched_decisions_count": matched_count,
        "decided_fraction": decided_fraction,
        "excluded_review_count": len(excluded_review_ids),
        "review_breakdown": {
            f"{rater1_name}_review_count": len(r1_review_ids),
            f"{rater2_name}_review_count": len(r2_review_ids),
            "both_review_count": len(both_review_ids),
            "excluded_review_ids": excluded_review_ids,
        },
        "label_counts": {
            rater1_name: {lbl: r1_all_counts.get(lbl, 0) for lbl in VALID_ROUTE_LABELS},
            rater2_name: {lbl: r2_all_counts.get(lbl, 0) for lbl in VALID_ROUTE_LABELS},
        },
        "confusion_matrix": {
            "rows": rater1_name,
            "cols": rater2_name,
            "labels": list(DECISION_LABELS),
            "counts": matrix,
        },
        "observed_agreement": round(p_o, 6),
        "expected_agreement": round(p_e, 6),
        "cohens_kappa": kappa_val,
        "kappa_status": kappa_status,
        "kappa_explanation": kappa_explanation,
        "tie_handling": "TIE is counted as a valid decision; REVIEW is excluded as an abstention.",
        "disagreement_count": len(disagreements),
        "disagreements": disagreements,
    }


def _load_ai_decisions_by_id(ai_journal_path: Path, direction: str) -> dict[str, str]:
    path = absolute_without_symlinks(ai_journal_path)
    decisions: dict[str, str] = {}
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict) or not isinstance(row.get("id"), str):
            raise ValueError(f"{path}:{line_no}: invalid AI judgment record")
        if row.get("direction") != direction:
            raise ValueError(
                f"{path}:{line_no}: direction {row.get('direction')!r} != {direction!r}"
            )
        item_id = row["id"]
        if item_id in decisions:
            raise ValueError(f"{path}:{line_no}: duplicate ID {item_id!r}")
        raw_decision = row.get("final_label") if "final_label" in row else row.get("majority_label")
        decisions[item_id] = _validate_decoded_label(
            raw_decision, field_name="ai_final_label", item_id=item_id
        )
    if not decisions:
        raise ValueError(f"{path}: no AI judgment records found")
    return decisions


def calibrate_direction(
    *,
    direction: str,
    ai_decisions_by_id: Mapping[str, str],
    human_decisions_by_id: Mapping[str, str],
    per_reviewer_decisions: Mapping[str, Mapping[str, str]] | None = None,
    evidence_status: str = "fixture_or_development",
    provenance: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Calculate AI-human Cohen's Kappa and inter-reviewer stats for one direction."""
    if direction not in DIRECTIONS:
        raise ValueError(f"unsupported direction {direction!r}")

    shared_ids = [item_id for item_id in ai_decisions_by_id if item_id in human_decisions_by_id]
    ai_only_ids = [item_id for item_id in ai_decisions_by_id if item_id not in human_decisions_by_id]
    human_only_ids = [item_id for item_id in human_decisions_by_id if item_id not in ai_decisions_by_id]

    ai_vec = [ai_decisions_by_id[item_id] for item_id in shared_ids]
    human_vec = [human_decisions_by_id[item_id] for item_id in shared_ids]

    agreement = compute_cohens_kappa(
        ai_vec,
        human_vec,
        item_ids=shared_ids,
        rater1_name="ai",
        rater2_name="human",
    )

    reviewer_summaries: dict[str, Any] = {}
    inter_reviewer_kappa: dict[str, Any] = {}
    if per_reviewer_decisions:
        reviewer_names = sorted(per_reviewer_decisions.keys())
        for rname in reviewer_names:
            rmap = per_reviewer_decisions[rname]
            r_shared = [item_id for item_id in ai_decisions_by_id if item_id in rmap]
            reviewer_summaries[rname] = compute_cohens_kappa(
                [ai_decisions_by_id[i] for i in r_shared],
                [rmap[i] for i in r_shared],
                item_ids=r_shared,
                rater1_name="ai",
                rater2_name="human",
            )
        for i in range(len(reviewer_names)):
            for j in range(i + 1, len(reviewer_names)):
                r_a, r_b = reviewer_names[i], reviewer_names[j]
                map_a, map_b = per_reviewer_decisions[r_a], per_reviewer_decisions[r_b]
                overlap = [item_id for item_id in map_a if item_id in map_b]
                inter_reviewer_kappa[f"{r_a}__vs__{r_b}"] = compute_cohens_kappa(
                    [map_a[k] for k in overlap],
                    [map_b[k] for k in overlap],
                    item_ids=overlap,
                    rater1_name="reviewer_1",
                    rater2_name="reviewer_2",
                )

    return {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "evidence_status": evidence_status,
        "direction": direction,
        "provenance": dict(provenance or {}),
        "alignment": {
            "ai_item_count": len(ai_decisions_by_id),
            "human_item_count": len(human_decisions_by_id),
            "overlapping_item_count": len(shared_ids),
            "excluded_ai_only_count": len(ai_only_ids),
            "excluded_human_only_count": len(human_only_ids),
            "reviewer_count": len(per_reviewer_decisions) if per_reviewer_decisions else 1,
        },
        "ai_vs_human": agreement,
        "per_reviewer_vs_ai": reviewer_summaries,
        "inter_reviewer_agreement": inter_reviewer_kappa,
    }


def write_calibration_report(
    direction_report: Mapping[str, Any],
    *,
    public_output_dir: Path = PUBLIC_OUTPUT_ROOT,
    public_allowed_root: Path | None = None,
    filename: str = "calibration.json",
) -> Path:
    """Merge a per-direction calibration report into safe public calibration.json."""
    direction = direction_report.get("direction")
    if direction not in DIRECTIONS:
        raise ValueError(f"unsupported direction {direction!r}")
    safe_public = ensure_public_directory(
        public_output_dir, allowed_root=public_allowed_root
    )
    out_path = safe_public / filename
    if out_path.exists():
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        if not isinstance(existing, dict):
            raise ValueError(f"{out_path}: expected JSON object")
        directions_map = dict(existing.get("directions") or {})
    else:
        directions_map = {}

    directions_map[direction] = dict(direction_report)
    statuses = {
        str(entry.get("evidence_status"))
        for entry in directions_map.values()
        if isinstance(entry, Mapping) and entry.get("evidence_status")
    }
    overall_status = (
        next(iter(statuses))
        if len(statuses) == 1
        else ("mixed_statuses" if statuses else str(direction_report.get("evidence_status", "unknown")))
    )
    payload = {
        "schema_version": 1,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "evidence_status": overall_status,
        "policy": (
            "Cohen's Kappa is computed separately per direction. "
            "TIE is counted as a valid decision; REVIEW is excluded as an abstention."
        ),
        "directions": directions_map,
    }
    return write_json_safe(out_path, payload, private=False)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--direction", choices=tuple(DIRECTIONS), required=True)
    parser.add_argument(
        "--ai-journal",
        type=Path,
        required=True,
        help="Private three-round AI judgments JSONL.",
    )
    parser.add_argument(
        "--human-decoded",
        type=Path,
        required=True,
        help="Private decoded human evaluation JSON produced by src.judging.human_eval import.",
    )
    parser.add_argument(
        "--evidence-status",
        choices=("fixture_or_development", "pilot", "held_out"),
        default="fixture_or_development",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PUBLIC_OUTPUT_ROOT,
        help="Safe public aggregate directory inside results/03-judging/.",
    )
    args = parser.parse_args(argv)

    try:
        ai_by_id = _load_ai_decisions_by_id(args.ai_journal, args.direction)
        human_path = absolute_without_symlinks(args.human_decoded)
        human_payload = json.loads(human_path.read_text(encoding="utf-8"))
        if not isinstance(human_payload, dict) or human_payload.get("direction") != args.direction:
            raise ValueError("human decoded payload direction does not match --direction")
        consensus = human_payload.get("consensus_decisions")
        if not isinstance(consensus, Mapping) or not consensus:
            raise ValueError("human decoded payload missing consensus_decisions")
        per_reviewer = human_payload.get("per_reviewer_decisions")

        ai_journal_path = absolute_without_symlinks(args.ai_journal)
        report = calibrate_direction(
            direction=args.direction,
            ai_decisions_by_id=ai_by_id,
            human_decisions_by_id=consensus,
            per_reviewer_decisions=per_reviewer if isinstance(per_reviewer, Mapping) else None,
            evidence_status=args.evidence_status,
            provenance={
                "ai_journal_sha256": sha256_file(ai_journal_path),
                "human_decoded_sha256": sha256_file(human_path),
                "blind_key_sha256": human_payload.get("blind_key_sha256"),
                "human_reviewers": sorted(per_reviewer.keys()) if isinstance(per_reviewer, Mapping) else [],
            },
        )
        write_calibration_report(report, public_output_dir=args.output_dir)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
