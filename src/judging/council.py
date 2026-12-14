"""Council of Judges (Bonus): multi-provider blind judging, majority voting, and redundancy analysis."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from .blinding import (
    VALID_ROUTE_LABELS,
    build_blind_assignments,
    decode_vote,
    present_blind_pair,
    sample_frozen_ids,
    save_blind_key,
    swap_mapping,
)
from .io_safety import (
    DIRECTION_SLUGS,
    DIRECTIONS,
    PUBLIC_OUTPUT_ROOT,
    absolute_without_symlinks,
    ensure_private_directory,
    ensure_public_directory,
    load_frozen_manifest,
    read_translation_records,
    sha256_file,
    validate_against_manifest,
    write_json_safe,
    write_jsonl_safe,
)
from .kappa import compute_cohens_kappa
from .prompts import PROMPT_VERSION, build_blind_round_prompt, parse_judge_response
from .providers import BaseJudgeProvider, create_provider, load_dotenv_if_present
from .three_round import (
    DEFAULT_FINAL_LABEL_POLICY,
    _is_low_confidence,
    judge_single_item,
)

COUNCIL_MODES = ("three_round", "single_blind")
SAFE_JUDGE_ID_RE = re.compile(r"^[A-Za-z0-9._-]+\Z")

PROVIDER_ENV_HINTS: dict[str, tuple[str, ...]] = {
    "mock": (),
    "openai": ("OPENAI_API_KEY",),
    "openrouter": ("OPENROUTER_API_KEY",),
    "groq": ("GROQ_API_KEY",),
    "anthropic": ("ANTHROPIC_API_KEY",),
    "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "jev": ("TYPESAFE_API_KEY",),
}


@dataclass(frozen=True)
class CouncilMember:
    """One independent judge sitting on the Council of Judges."""

    judge_id: str
    provider: BaseJudgeProvider


def parse_judge_spec(spec: str) -> tuple[str, str, str]:
    """Parse 'judge_id=provider:model' or 'provider:model' CLI specification."""
    text = spec.strip()
    if "=" in text:
        judge_id, rest = text.split("=", 1)
        judge_id = judge_id.strip()
    else:
        judge_id = ""
        rest = text
    if ":" not in rest:
        raise ValueError(
            f"invalid judge spec {spec!r}; expected 'provider:model' or 'id=provider:model'"
        )
    provider_name, model = rest.split(":", 1)
    provider_name = provider_name.strip().lower()
    model = model.strip()
    if not provider_name or not model:
        raise ValueError(f"invalid judge spec {spec!r}; provider and model must be nonempty")
    if not judge_id:
        judge_id = f"{provider_name}__{model.replace('/', '_')}"
    return judge_id, provider_name, model


def aggregate_council_vote(
    votes_by_judge: Mapping[str, str | None],
    *,
    expected_judge_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compute strict majority council decision supporting direct, pivot, TIE, and REVIEW.

    Missing or failed judges (None or absent from votes_by_judge when expected_judge_ids
    is supplied) are counted as REVIEW abstentions in the council denominator so a minority
    of surviving judges cannot claim a false majority.
    """
    if not votes_by_judge and not expected_judge_ids:
        raise ValueError("cannot aggregate empty council votes")

    judge_order = (
        list(expected_judge_ids)
        if expected_judge_ids is not None
        else list(votes_by_judge.keys())
    )
    if not judge_order:
        raise ValueError("cannot aggregate empty council votes")

    normalized_votes: dict[str, str] = {}
    missing_or_failed: list[str] = []
    for jid in judge_order:
        raw = votes_by_judge.get(jid)
        if raw is None:
            normalized_votes[jid] = "REVIEW"
            missing_or_failed.append(jid)
            continue
        if raw not in VALID_ROUTE_LABELS:
            raise ValueError(f"invalid council vote label {raw!r} for judge {jid!r}")
        normalized_votes[jid] = raw

    total_judges = len(judge_order)
    votes = list(normalized_votes.values())
    counts = Counter(votes)
    decided_votes = [v for v in votes if v != "REVIEW"]
    decided_counts = Counter(decided_votes)

    if len(set(votes)) == 1 and votes[0] != "REVIEW" and not missing_or_failed:
        majority_label = votes[0]
        outcome_type = "unanimous"
    elif decided_counts:
        top_label, top_count = decided_counts.most_common(1)[0]
        if top_count > total_judges / 2:
            majority_label = top_label
            outcome_type = "majority_with_dissent"
        else:
            majority_label = "REVIEW"
            outcome_type = "split_or_abstained"
    else:
        majority_label = "REVIEW"
        outcome_type = "split_or_abstained"

    dissenting_judges = (
        sorted(jid for jid, lbl in normalized_votes.items() if lbl != majority_label)
        if outcome_type == "majority_with_dissent"
        else []
    )
    return {
        "majority_label": majority_label,
        "outcome_type": outcome_type,
        "vote_counts": {lbl: counts.get(lbl, 0) for lbl in VALID_ROUTE_LABELS},
        "dissenting_judges": dissenting_judges,
        "missing_or_failed_judges": sorted(missing_or_failed),
        "has_disagreement": len(set(votes)) > 1 or bool(missing_or_failed),
    }


def identify_redundant_judges(
    *,
    judge_ids: Sequence[str],
    decisions_by_judge: Mapping[str, Mapping[str, str]],
    item_ids: Sequence[str],
    pairwise_kappa: Mapping[str, Mapping[str, Any]],
    redundancy_kappa_threshold: float = 0.85,
    redundancy_agreement_threshold: float = 0.90,
    min_matched: int = 1,
) -> dict[str, Any]:
    """Identify high-agreement judge pairs and potentially redundant council members.

    A judge is flagged as potentially redundant when:
    1. Removing it causes 0 flips in council majority decisions (leave-one-out impact = 0), AND
    2. It belongs to at least one high-agreement judge pair meeting the Kappa and
       observed-agreement thresholds.
    """
    n_items = len(item_ids)
    baseline_majority = {
        item_id: aggregate_council_vote(
            {jid: decisions_by_judge[jid][item_id] for jid in judge_ids}
        )["majority_label"]
        for item_id in item_ids
    }

    leave_one_out: dict[str, dict[str, Any]] = {}
    if len(judge_ids) >= 2:
        for removed in judge_ids:
            others = [j for j in judge_ids if j != removed]
            flips = 0
            for item_id in item_ids:
                alt = aggregate_council_vote(
                    {jid: decisions_by_judge[jid][item_id] for jid in others}
                )["majority_label"]
                if alt != baseline_majority[item_id]:
                    flips += 1
            leave_one_out[removed] = {
                "flips_without_judge": flips,
                "flip_rate": round(flips / n_items, 6) if n_items else 0.0,
            }
    else:
        for jid in judge_ids:
            leave_one_out[jid] = {"flips_without_judge": n_items, "flip_rate": 1.0 if n_items else 0.0}

    high_agreement_pairs: list[dict[str, Any]] = []
    partners_by_judge: dict[str, list[dict[str, Any]]] = {jid: [] for jid in judge_ids}

    for pair_key, stats in pairwise_kappa.items():
        matched = int(stats["matched_decisions_count"])
        p_o = stats["observed_agreement"]
        kappa = stats["cohens_kappa"]
        kappa_status = stats["kappa_status"]
        if matched < min_matched or p_o is None:
            continue
        meets_kappa = (
            (kappa is not None and kappa >= redundancy_kappa_threshold)
            or (kappa_status == "undefined_zero_variance" and p_o >= redundancy_agreement_threshold)
        )
        if meets_kappa and p_o >= redundancy_agreement_threshold:
            j_a, j_b = pair_key.split("__vs__", 1)
            entry = {
                "pair": pair_key,
                "judge_a": j_a,
                "judge_b": j_b,
                "matched_decisions_count": matched,
                "observed_agreement": p_o,
                "cohens_kappa": kappa,
                "kappa_status": kappa_status,
            }
            high_agreement_pairs.append(entry)
            partners_by_judge[j_a].append({"partner": j_b, "cohens_kappa": kappa, "observed_agreement": p_o})
            partners_by_judge[j_b].append({"partner": j_a, "cohens_kappa": kappa, "observed_agreement": p_o})

    potentially_redundant: list[dict[str, Any]] = []
    for jid in judge_ids:
        if not partners_by_judge[jid]:
            continue
        flips = leave_one_out[jid]["flips_without_judge"]
        if len(judge_ids) >= 3 and flips == 0:
            reason = "zero_leave_one_out_impact_and_high_agreement"
        else:
            reason = "high_pairwise_agreement_partner"
        potentially_redundant.append({
            "judge_id": jid,
            "leave_one_out_flips": flips,
            "redundancy_reason": reason,
            "high_agreement_partners": partners_by_judge[jid],
        })

    return {
        "thresholds": {
            "redundancy_kappa_threshold": redundancy_kappa_threshold,
            "redundancy_agreement_threshold": redundancy_agreement_threshold,
            "min_matched": min_matched,
        },
        "leave_one_out_impact": leave_one_out,
        "high_agreement_pairs": high_agreement_pairs,
        "potentially_redundant_judges": potentially_redundant,
    }


def _judge_single_blind(
    record: Mapping[str, str],
    *,
    direction: str,
    mapping: Mapping[str, str],
    provider: BaseJudgeProvider,
    temperature: float,
    seed: int | None,
    max_tokens: int,
    low_confidence_threshold: float | None = None,
) -> dict[str, Any]:
    pair = present_blind_pair(record, mapping)
    system_prompt, user_prompt = build_blind_round_prompt(
        direction=direction,
        source=pair["source"],
        candidate_a=pair["candidate_A"],
        candidate_b=pair["candidate_B"],
        round_number=1,
    )
    response = provider.judge(
        system_prompt,
        user_prompt,
        temperature=temperature,
        seed=seed,
        max_tokens=max_tokens,
    )
    parsed = parse_judge_response(response.raw_text)
    decoded = decode_vote(parsed["label"], mapping)
    confidence = parsed.get("confidence")
    low_conf = _is_low_confidence(confidence, low_confidence_threshold)
    final_label = "REVIEW" if low_conf else decoded
    return {
        "schema_version": 1,
        "direction": direction,
        "id": record["id"],
        "prompt_version": PROMPT_VERSION,
        "mode": "single_blind",
        "hidden_mapping": dict(mapping),
        "raw_label": parsed["label"],
        "decoded_route": decoded,
        "confidence": confidence,
        "low_confidence_detected": low_conf,
        "final_label": final_label,
        "reason": parsed["reason"],
        "provider": response.provider,
        "model": response.model,
        "resolved_model": response.resolved_model,
        "created_at": response.created_at,
        "usage": response.usage,
        "raw_api_response": response.raw_api_response,
    }


def _load_judge_journal(
    path: Path,
    direction: str,
    *,
    mode: str,
    expected_assignments: Mapping[str, Mapping[str, str]] | None = None,
) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    completed: dict[str, dict[str, Any]] = {}
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_no}: corrupted JSON in council journal") from exc
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"].strip():
            raise ValueError(f"{path}:{line_no}: invalid council journal row")
        item_id = row["id"]
        if item_id in completed:
            raise ValueError(f"{path}:{line_no}: duplicate ID {item_id!r} in council journal")
        if row.get("direction") != direction:
            raise ValueError(
                f"{path}:{line_no}: direction {row.get('direction')!r} != {direction!r}"
            )
        if row.get("prompt_version") != PROMPT_VERSION:
            raise ValueError(f"{path}:{line_no}: prompt_version mismatch in council journal")
        if row.get("final_label") not in VALID_ROUTE_LABELS:
            raise ValueError(
                f"{path}:{line_no}: invalid final_label {row.get('final_label')!r} in council journal"
            )
        if not row.get("judge_error"):
            if mode == "three_round":
                hidden = row.get("hidden_mappings")
                if (
                    not isinstance(hidden, Mapping)
                    or not isinstance(hidden.get("round_1"), Mapping)
                    or not isinstance(hidden.get("round_2"), Mapping)
                ):
                    raise ValueError(f"{path}:{line_no}: missing hidden_mappings in council journal")
                if dict(hidden["round_2"]) != swap_mapping(hidden["round_1"]):
                    raise ValueError(
                        f"{path}:{line_no}: corrupted Round 2 swap mapping for ID {item_id!r}"
                    )
                if expected_assignments is not None and item_id in expected_assignments:
                    if dict(hidden["round_1"]) != dict(expected_assignments[item_id]):
                        raise ValueError(
                            f"{path}:{line_no}: blind mapping mismatch on resume for ID {item_id!r}"
                        )
            else:
                hidden_one = row.get("hidden_mapping")
                if not isinstance(hidden_one, Mapping):
                    raise ValueError(f"{path}:{line_no}: missing hidden_mapping in council journal")
                if expected_assignments is not None and item_id in expected_assignments:
                    if dict(hidden_one) != dict(expected_assignments[item_id]):
                        raise ValueError(
                            f"{path}:{line_no}: blind mapping mismatch on resume for ID {item_id!r}"
                        )
        completed[item_id] = row
    return completed


def run_council_evaluation(
    *,
    records: Sequence[Mapping[str, str]],
    direction: str,
    members: Sequence[CouncilMember],
    private_output_dir: Path,
    public_output_dir: Path = PUBLIC_OUTPUT_ROOT,
    public_allowed_root: Path | None = None,
    mode: str = "three_round",
    sample_size: int = 0,
    seed: int = 42,
    policy: str = DEFAULT_FINAL_LABEL_POLICY,
    temperature: float = 0.0,
    max_tokens: int = 512,
    input_sha256: str = "",
    manifest_sha256: str | None = None,
    evidence_status: str = "fixture_or_development",
    redundancy_kappa_threshold: float = 0.85,
    redundancy_agreement_threshold: float = 0.90,
    min_matched: int = 1,
    low_confidence_threshold: float | None = None,
    allow_judge_failures: bool = False,
    resume: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run independent multi-provider Council of Judges evaluation for one direction."""
    if direction not in DIRECTIONS:
        raise ValueError(f"unsupported direction {direction!r}")
    if mode not in COUNCIL_MODES:
        raise ValueError(f"unsupported council mode {mode!r}; expected one of {COUNCIL_MODES}")
    if len(members) < 2:
        raise ValueError("Council of Judges requires at least 2 independent judges")
    judge_ids = [m.judge_id for m in members]
    if len(set(judge_ids)) != len(judge_ids):
        raise ValueError("council judge_ids must be unique")
    for jid in judge_ids:
        if not SAFE_JUDGE_ID_RE.fullmatch(jid) or ".." in jid:
            raise ValueError(
                f"invalid judge_id {jid!r}; use only alphanumeric, '.', '_', '-' characters"
            )

    safe_private = ensure_private_directory(private_output_dir)
    safe_public = ensure_public_directory(
        public_output_dir, allowed_root=public_allowed_root
    )

    all_ids = [row["id"] for row in records]
    selected_ids = sample_frozen_ids(all_ids, sample_size, seed)
    by_id = {row["id"]: row for row in records}
    selected_records = [by_id[item_id] for item_id in selected_ids]
    assignments = build_blind_assignments(direction, selected_ids, seed)
    slug = DIRECTION_SLUGS[direction]

    key_path = save_blind_key(
        safe_private,
        direction=direction,
        seed=seed,
        manifest_sha256=manifest_sha256,
        input_sha256=input_sha256,
        assignments=assignments,
        filename=f"{slug}-council-blind-key.json",
    )

    rounds_per_item = 3 if mode == "three_round" else 1
    required_env_vars = sorted({
        var
        for m in members
        for var in PROVIDER_ENV_HINTS.get(m.provider.provider_name, ())
    })

    if dry_run:
        return {
            "dry_run": True,
            "direction": direction,
            "mode": mode,
            "sample_size": len(selected_records),
            "judge_count": len(members),
            "judges": [
                {"judge_id": m.judge_id, "provider": m.provider.provider_name, "model": m.provider.model}
                for m in members
            ],
            "required_env_vars": required_env_vars,
            "planned_api_calls": len(selected_records) * len(members) * rounds_per_item,
            "blind_key_written": str(key_path),
            "seed": seed,
        }

    decisions_by_judge: dict[str, dict[str, str]] = {}
    failed_items_by_judge: dict[str, set[str]] = {}
    judge_metadata: list[dict[str, Any]] = []

    for member in members:
        journal_path = safe_private / f"{slug}-council-{member.judge_id}.jsonl"
        completed = (
            _load_judge_journal(
                journal_path,
                direction,
                mode=mode,
                expected_assignments=assignments,
            )
            if resume
            else {}
        )
        if journal_path.exists() and not resume:
            raise ValueError(
                f"private council journal already exists: {journal_path}; pass resume=True or choose a new directory"
            )

        def _snapshot_judge_rows() -> list[dict[str, Any]]:
            selected_set = set(selected_ids)
            rows_out = [completed[i] for i in selected_ids if i in completed]
            rows_out.extend(r for i, r in completed.items() if i not in selected_set)
            return rows_out

        ordered_rows: list[dict[str, Any]] = []
        failed_ids: set[str] = set()
        for rec in selected_records:
            item_id = rec["id"]
            if item_id in completed:
                existing_row = completed[item_id]
                ordered_rows.append(existing_row)
                if existing_row.get("judge_error"):
                    failed_ids.add(item_id)
                continue
            try:
                if mode == "three_round":
                    row = judge_single_item(
                        rec,
                        direction=direction,
                        mapping_r1=assignments[item_id],
                        provider=member.provider,
                        policy=policy,
                        temperature=temperature,
                        seed=seed,
                        max_tokens=max_tokens,
                        low_confidence_threshold=low_confidence_threshold,
                    )
                else:
                    row = _judge_single_blind(
                        rec,
                        direction=direction,
                        mapping=assignments[item_id],
                        provider=member.provider,
                        temperature=temperature,
                        seed=seed,
                        max_tokens=max_tokens,
                        low_confidence_threshold=low_confidence_threshold,
                    )
            except (RuntimeError, ValueError, OSError) as exc:
                if not allow_judge_failures:
                    raise
                failed_ids.add(item_id)
                row = {
                    "schema_version": 1,
                    "direction": direction,
                    "id": item_id,
                    "prompt_version": PROMPT_VERSION,
                    "mode": mode,
                    "final_label": "REVIEW",
                    "judge_error": str(exc),
                    "provider": member.provider.provider_name,
                    "model": member.provider.model,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                }
            completed[item_id] = row
            ordered_rows.append(row)
            write_jsonl_safe(journal_path, _snapshot_judge_rows(), private=True)
        write_jsonl_safe(journal_path, _snapshot_judge_rows(), private=True)

        failed_items_by_judge[member.judge_id] = failed_ids
        decisions_by_judge[member.judge_id] = {
            row["id"]: row["final_label"] for row in ordered_rows
        }
        counts = Counter(decisions_by_judge[member.judge_id].values())
        judge_metadata.append({
            "judge_id": member.judge_id,
            "provider": member.provider.provider_name,
            "model": member.provider.model,
            "label_counts": {lbl: counts.get(lbl, 0) for lbl in VALID_ROUTE_LABELS},
            "failed_item_count": len(failed_ids),
        })

    # Aggregate council majority per item & save private merged council record.
    majority_by_id: dict[str, str] = {}
    outcome_counts: Counter[str] = Counter()
    majority_counts: Counter[str] = Counter()
    disagreement_ids: list[str] = []
    split_or_abstained_ids: list[str] = []
    failed_judge_item_ids: list[str] = []
    private_merged_rows: list[dict[str, Any]] = []
    dissent_counts_by_judge: Counter[str] = Counter()

    for item_id in selected_ids:
        votes: dict[str, str | None] = {
            jid: (
                None
                if item_id in failed_items_by_judge[jid]
                else decisions_by_judge[jid][item_id]
            )
            for jid in judge_ids
        }
        agg = aggregate_council_vote(votes, expected_judge_ids=judge_ids)
        majority_by_id[item_id] = agg["majority_label"]
        outcome_counts[agg["outcome_type"]] += 1
        majority_counts[agg["majority_label"]] += 1
        if agg["has_disagreement"]:
            disagreement_ids.append(item_id)
        if agg["outcome_type"] == "split_or_abstained":
            split_or_abstained_ids.append(item_id)
        if agg["missing_or_failed_judges"]:
            failed_judge_item_ids.append(item_id)
        for d_jid in agg["dissenting_judges"]:
            dissent_counts_by_judge[d_jid] += 1
        private_merged_rows.append({
            "direction": direction,
            "id": item_id,
            "votes_by_judge": {jid: decisions_by_judge[jid][item_id] for jid in judge_ids},
            **agg,
        })

    write_jsonl_safe(
        safe_private / f"{slug}-council-merged.jsonl",
        private_merged_rows,
        private=True,
    )

    # Pairwise Cohen's Kappa between every pair of judges.
    pairwise_kappa: dict[str, dict[str, Any]] = {}
    for i in range(len(judge_ids)):
        for j in range(i + 1, len(judge_ids)):
            j_a, j_b = judge_ids[i], judge_ids[j]
            pairwise_kappa[f"{j_a}__vs__{j_b}"] = compute_cohens_kappa(
                [decisions_by_judge[j_a][item_id] for item_id in selected_ids],
                [decisions_by_judge[j_b][item_id] for item_id in selected_ids],
                item_ids=selected_ids,
                rater1_name="judge_a",
                rater2_name="judge_b",
            )

    redundancy = identify_redundant_judges(
        judge_ids=judge_ids,
        decisions_by_judge=decisions_by_judge,
        item_ids=selected_ids,
        pairwise_kappa=pairwise_kappa,
        redundancy_kappa_threshold=redundancy_kappa_threshold,
        redundancy_agreement_threshold=redundancy_agreement_threshold,
        min_matched=min_matched,
    )

    total = len(selected_ids)
    for meta in judge_metadata:
        jid = meta["judge_id"]
        meta["dissent_from_majority_count"] = dissent_counts_by_judge.get(jid, 0)
        meta["dissent_from_majority_rate"] = round(
            dissent_counts_by_judge.get(jid, 0) / total, 6
        )

    decided_count = (
        majority_counts.get("direct", 0)
        + majority_counts.get("pivot", 0)
        + majority_counts.get("TIE", 0)
    )
    direction_summary = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "evidence_status": evidence_status,
        "direction": direction,
        "provenance": {
            "mode": mode,
            "prompt_version": PROMPT_VERSION,
            "seed": seed,
            "temperature": temperature,
            "final_label_policy": policy if mode == "three_round" else "single_blind",
            "input_sha256": input_sha256,
            "manifest_sha256": manifest_sha256,
            "distinct_providers": sorted({m.provider.provider_name for m in members}),
        },
        "sample_size": total,
        "judges": judge_metadata,
        "majority_decision_counts": {
            lbl: majority_counts.get(lbl, 0) for lbl in VALID_ROUTE_LABELS
        },
        "coverage": {
            "total_items": total,
            "decided_count": decided_count,
            "decided_fraction": round(decided_count / total, 6),
            "review_count": majority_counts.get("REVIEW", 0),
        },
        "agreement_patterns": {
            "unanimous_count": outcome_counts.get("unanimous", 0),
            "unanimous_rate": round(outcome_counts.get("unanimous", 0) / total, 6),
            "majority_with_dissent_count": outcome_counts.get("majority_with_dissent", 0),
            "split_or_abstained_count": outcome_counts.get("split_or_abstained", 0),
            "disagreement_item_count": len(disagreement_ids),
            "disagreement_ids": disagreement_ids,
            "split_or_abstained_ids": split_or_abstained_ids,
            "items_with_failed_judges_count": len(failed_judge_item_ids),
            "items_with_failed_judges_ids": failed_judge_item_ids,
        },
        "pairwise_cohens_kappa": pairwise_kappa,
        "redundancy_analysis": redundancy,
    }

    public_path = safe_public / "council.json"
    if public_path.exists():
        existing = json.loads(public_path.read_text(encoding="utf-8"))
        directions_map = dict(existing.get("directions") or {}) if isinstance(existing, dict) else {}
    else:
        directions_map = {}

    directions_map[direction] = direction_summary
    write_json_safe(
        public_path,
        {
            "schema_version": 1,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "directions": directions_map,
        },
        private=False,
    )
    return direction_summary


def main(argv: Sequence[str] | None = None) -> None:
    load_dotenv_if_present()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("translations", type=Path)
    parser.add_argument("--direction", choices=tuple(DIRECTIONS), required=True)
    parser.add_argument(
        "--judge",
        dest="judges",
        action="append",
        required=True,
        help="Judge spec 'provider:model' or 'id=provider:model' (repeat >=2 times).",
    )
    parser.add_argument("--mode", choices=COUNCIL_MODES, default="three_round")
    parser.add_argument("--sample-size", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--settings", type=Path)
    parser.add_argument("--private-output-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=PUBLIC_OUTPUT_ROOT)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    try:
        records, input_sha = read_translation_records(args.translations)
        manifest_sha = None
        evidence_status = "fixture_or_development"
        if args.manifest is not None:
            if args.settings is None:
                raise ValueError("--settings is required with --manifest")
            manifest, manifest_sha = load_frozen_manifest(args.manifest)
            settings = json.loads(
                absolute_without_symlinks(args.settings).read_text(encoding="utf-8")
            )
            validate_against_manifest(
                records, manifest, manifest_sha, settings, args.direction, input_sha
            )
            evidence_status = "held_out"

        members = [
            CouncilMember(
                judge_id=jid,
                provider=create_provider(pname, model),
            )
            for jid, pname, model in (parse_judge_spec(spec) for spec in args.judges)
        ]
        summary = run_council_evaluation(
            records=records,
            direction=args.direction,
            members=members,
            private_output_dir=args.private_output_dir,
            public_output_dir=args.output_dir,
            mode=args.mode,
            sample_size=args.sample_size,
            seed=args.seed,
            temperature=args.temperature,
            input_sha256=input_sha,
            manifest_sha256=manifest_sha,
            evidence_status=evidence_status,
            resume=args.resume,
            dry_run=args.dry_run,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
