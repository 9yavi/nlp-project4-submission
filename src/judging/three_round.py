"""Three-round blind A/B AI judging engine and CLI for M3."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from .blinding import (
    VALID_ROUTE_LABELS,
    build_blind_assignments,
    build_sample_declaration,
    decode_vote,
    load_blind_key,
    present_blind_pair,
    sample_frozen_ids,
    save_blind_key,
    swap_mapping,
)
from .io_safety import (
    DEFAULT_MANIFEST,
    DIRECTION_SLUGS,
    DIRECTIONS,
    FORWARD,
    PUBLIC_OUTPUT_ROOT,
    REVERSE,
    absolute_without_symlinks,
    ensure_private_directory,
    ensure_public_directory,
    load_frozen_manifest,
    read_translation_records,
    sha256_file,
    validate_against_manifest,
    validate_paired_directions,
    write_json_safe,
    write_jsonl_safe,
)
from .prompts import (
    PROMPT_VERSION,
    build_blind_round_prompt,
    build_reference_round_prompt,
    parse_judge_response,
)
from .providers import (
    DEFAULT_MAX_RETRY_WAIT_SECONDS,
    BaseJudgeProvider,
    create_provider,
    load_dotenv_if_present,
)

FINAL_LABEL_POLICIES = ("strict_consensus", "majority_decided")
DEFAULT_FINAL_LABEL_POLICY = "strict_consensus"
RUN_MODES = ("pilot", "full")
PILOT_MAX_ITEMS = 20
DEFAULT_GEMINI_REQUEST_DELAY = 4.5

# Reference per-1M-token USD pricing used ONLY for pre-run cost estimates and optional
# measured-token cost conversion (overrideable via CLI or function args).
# Output token rates also apply to Gemini thinking tokens (thoughtsTokenCount).
MODEL_PRICING_PER_1M_TOKENS: dict[str, tuple[float, float]] = {
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.0-flash": (0.10, 0.40),
    "gpt-4o-mini": (0.15, 0.60),
}
DEFAULT_ESTIMATED_OUTPUT_TOKENS_PER_CALL = 180


def _lookup_model_pricing(
    model_name: str,
    *,
    input_price_per_1m: float | None = None,
    output_price_per_1m: float | None = None,
) -> tuple[float | None, float | None, str]:
    if input_price_per_1m is not None or output_price_per_1m is not None:
        if input_price_per_1m is None or output_price_per_1m is None:
            raise ValueError(
                "both input_price_per_1m and output_price_per_1m must be provided together"
            )
        if input_price_per_1m < 0 or output_price_per_1m < 0:
            raise ValueError("token prices must be non-negative")
        return float(input_price_per_1m), float(output_price_per_1m), "user_override"
    normalized = model_name.strip().lower()
    for prefix, rates in MODEL_PRICING_PER_1M_TOKENS.items():
        if normalized == prefix or normalized.startswith(f"{prefix}-"):
            return rates[0], rates[1], f"reference_table:{prefix}"
    return None, None, "unknown_model_pricing"


def estimate_run_cost(
    remaining_records: Sequence[Mapping[str, str]],
    *,
    direction: str,
    provider_name: str,
    model_name: str,
    estimated_output_tokens_per_call: int = DEFAULT_ESTIMATED_OUTPUT_TOKENS_PER_CALL,
    input_price_per_1m: float | None = None,
    output_price_per_1m: float | None = None,
) -> dict[str, Any]:
    """Compute a transparent pre-run token and USD cost ESTIMATE (never measured)."""
    planned_calls = len(remaining_records) * 3
    if provider_name == "mock":
        return {
            "cost_basis": "ESTIMATE_NOT_MEASURED",
            "provider": provider_name,
            "model": model_name,
            "planned_api_calls": planned_calls,
            "estimated_input_tokens": 0,
            "estimated_output_tokens": 0,
            "estimated_total_tokens": 0,
            "pricing_source": "mock_zero_cost",
            "pricing_per_1m_usd": {"input": 0.0, "output": 0.0},
            "estimated_cost_usd": 0.0,
            "note": "Offline mock provider; zero live API cost.",
        }

    total_prompt_chars = 0
    for rec in remaining_records:
        pair = {"source": rec["source"], "candidate_A": rec["direct"], "candidate_B": rec["pivot"]}
        sys1, usr1 = build_blind_round_prompt(
            direction=direction,
            source=pair["source"],
            candidate_a=pair["candidate_A"],
            candidate_b=pair["candidate_B"],
            round_number=1,
        )
        sys2, usr2 = build_blind_round_prompt(
            direction=direction,
            source=pair["source"],
            candidate_a=pair["candidate_B"],
            candidate_b=pair["candidate_A"],
            round_number=2,
        )
        sys3, usr3 = build_reference_round_prompt(
            direction=direction,
            source=pair["source"],
            reference=rec["reference"],
            candidate_a=pair["candidate_A"],
            candidate_b=pair["candidate_B"],
        )
        total_prompt_chars += (
            len(sys1) + len(usr1) + len(sys2) + len(usr2) + len(sys3) + len(usr3)
        )

    # Conservative character-to-token ratio (~3.5 chars/token for multilingual Cyrillic/Latin + JSON).
    est_input_tokens = int(round(total_prompt_chars / 3.5)) if planned_calls else 0
    est_output_tokens = planned_calls * int(estimated_output_tokens_per_call)
    est_total_tokens = est_input_tokens + est_output_tokens

    in_rate, out_rate, pricing_source = _lookup_model_pricing(
        model_name,
        input_price_per_1m=input_price_per_1m,
        output_price_per_1m=output_price_per_1m,
    )
    if in_rate is not None and out_rate is not None:
        est_cost = round(
            (est_input_tokens / 1_000_000.0) * in_rate
            + (est_output_tokens / 1_000_000.0) * out_rate,
            6,
        )
    else:
        est_cost = None

    return {
        "cost_basis": "ESTIMATE_NOT_MEASURED",
        "provider": provider_name,
        "model": model_name,
        "planned_api_calls": planned_calls,
        "estimated_input_tokens": est_input_tokens,
        "estimated_output_tokens": est_output_tokens,
        "estimated_total_tokens": est_total_tokens,
        "estimated_output_tokens_per_call": int(estimated_output_tokens_per_call),
        "pricing_source": pricing_source,
        "pricing_per_1m_usd": {"input": in_rate, "output": out_rate},
        "estimated_cost_usd": est_cost,
        "note": (
            "Pre-run ESTIMATE based on prompt length (~3.5 chars/token) and reference rates; "
            "actual billed tokens and reasoning/thought tokens will be reported separately as MEASURED_FROM_API_USAGE after execution."
        ),
    }


def _extract_call_tokens(usage: Mapping[str, Any] | None) -> tuple[int, int, int, int, bool]:
    """Return (input_tokens, output_tokens, thoughts_tokens, total_tokens, has_usage)."""
    if not isinstance(usage, Mapping) or not usage:
        return 0, 0, 0, 0, False

    def _as_int(key: str) -> int | None:
        val = usage.get(key)
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            return None
        return max(0, int(val))

    # Gemini usageMetadata keys
    if any(k in usage for k in ("promptTokenCount", "candidatesTokenCount", "totalTokenCount")):
        inp = _as_int("promptTokenCount") or 0
        out = _as_int("candidatesTokenCount") or 0
        thoughts = _as_int("thoughtsTokenCount") or 0
        total = _as_int("totalTokenCount")
        if total is None:
            total = inp + out + thoughts
        return inp, out, thoughts, total, True

    # OpenAI / OpenRouter / Groq keys
    if any(k in usage for k in ("prompt_tokens", "completion_tokens", "total_tokens")):
        inp = _as_int("prompt_tokens") or 0
        out = _as_int("completion_tokens") or 0
        total = _as_int("total_tokens")
        if total is None:
            total = inp + out
        return inp, out, 0, total, True

    # Anthropic keys
    if any(k in usage for k in ("input_tokens", "output_tokens")):
        inp = _as_int("input_tokens") or 0
        out = _as_int("output_tokens") or 0
        return inp, out, 0, inp + out, True

    return 0, 0, 0, 0, False


def summarize_measured_usage(
    private_records: Sequence[Mapping[str, Any]],
    *,
    provider_name: str,
    model_name: str,
    input_price_per_1m: float | None = None,
    output_price_per_1m: float | None = None,
) -> dict[str, Any]:
    """Aggregate actual API-reported token usage and measured cost across completed records."""
    total_calls = 0
    calls_with_usage = 0
    inp_total = 0
    out_total = 0
    thoughts_total = 0
    grand_total = 0

    for rec in private_records:
        raw_votes = rec.get("raw_votes")
        if not isinstance(raw_votes, Mapping):
            continue
        for rk in ("round_1", "round_2", "round_3"):
            vote = raw_votes.get(rk)
            if not isinstance(vote, Mapping):
                continue
            total_calls += 1
            inp, out, thoughts, tot, has_usage = _extract_call_tokens(vote.get("usage"))
            if has_usage:
                calls_with_usage += 1
                inp_total += inp
                out_total += out
                thoughts_total += thoughts
                grand_total += tot

    if provider_name == "mock":
        return {
            "cost_basis": "MEASURED_FROM_API_USAGE",
            "total_api_calls": total_calls,
            "calls_with_usage": calls_with_usage,
            "measured_input_tokens": inp_total,
            "measured_output_tokens": out_total,
            "measured_thoughts_tokens": thoughts_total,
            "measured_total_tokens": grand_total,
            "pricing_source": "mock_zero_cost",
            "pricing_per_1m_usd": {"input": 0.0, "output": 0.0},
            "measured_cost_usd": 0.0,
            "note": "Offline mock provider; zero live API cost.",
        }

    in_rate, out_rate, pricing_source = _lookup_model_pricing(
        model_name,
        input_price_per_1m=input_price_per_1m,
        output_price_per_1m=output_price_per_1m,
    )
    # Gemini bills thoughtsTokenCount at the output token rate.
    billable_output_tokens = out_total + thoughts_total
    if calls_with_usage > 0 and in_rate is not None and out_rate is not None:
        measured_cost = round(
            (inp_total / 1_000_000.0) * in_rate
            + (billable_output_tokens / 1_000_000.0) * out_rate,
            6,
        )
        note = (
            "Measured directly from provider usage metadata across all API calls "
            "(thoughts tokens included at output token rate)."
            if calls_with_usage == total_calls
            else f"Partial usage metadata reported ({calls_with_usage}/{total_calls} calls)."
        )
    else:
        measured_cost = None
        note = (
            "Measured cost unavailable because provider returned no usage metadata."
            if calls_with_usage == 0
            else "Measured cost unavailable because model pricing is unknown; supply --input-price-per-1m and --output-price-per-1m."
        )

    return {
        "cost_basis": "MEASURED_FROM_API_USAGE",
        "total_api_calls": total_calls,
        "calls_with_usage": calls_with_usage,
        "measured_input_tokens": inp_total,
        "measured_output_tokens": out_total,
        "measured_thoughts_tokens": thoughts_total,
        "measured_total_tokens": grand_total,
        "pricing_source": pricing_source,
        "pricing_per_1m_usd": {"input": in_rate, "output": out_rate},
        "measured_cost_usd": measured_cost,
        "note": note,
    }


def _is_low_confidence(
    confidence: str | float | None,
    threshold: float | None = None,
) -> bool:
    if confidence is None:
        return False
    if isinstance(confidence, str):
        return confidence.strip().lower() == "low"
    if isinstance(confidence, (int, float)):
        cutoff = 0.5 if threshold is None else threshold
        return float(confidence) < cutoff
    return False


def resolve_three_round_votes(
    *,
    raw_r1: str,
    raw_r2: str,
    raw_r3: str,
    decoded_r1: str,
    decoded_r2: str,
    decoded_r3: str,
    policy: str = DEFAULT_FINAL_LABEL_POLICY,
    low_confidence_detected: bool = False,
) -> dict[str, Any]:
    """Compare decoded R1/R2/R3 votes, detect position bias/conflicts, and apply policy."""
    if policy not in FINAL_LABEL_POLICIES:
        raise ValueError(
            f"unsupported final_label_policy {policy!r}; expected one of {FINAL_LABEL_POLICIES}"
        )
    for label in (decoded_r1, decoded_r2, decoded_r3):
        if label not in VALID_ROUTE_LABELS:
            raise ValueError(f"invalid decoded route label {label!r}")

    votes = (decoded_r1, decoded_r2, decoded_r3)
    has_review_vote = "REVIEW" in votes
    r1_r2_consistent = decoded_r1 == decoded_r2
    r1_r2_conflict = not r1_r2_consistent
    slot_a_bias = raw_r1 == "A" and raw_r2 == "A"
    slot_b_bias = raw_r1 == "B" and raw_r2 == "B"
    same_slot_bias = slot_a_bias or slot_b_bias
    blind_consensus = decoded_r1 if r1_r2_consistent else "REVIEW"

    r3_conflict = decoded_r3 != decoded_r1 or decoded_r3 != decoded_r2
    r3_changed_from_blind_consensus = (
        blind_consensus != "REVIEW" and decoded_r3 != blind_consensus
    )
    any_conflict = len(set(votes)) > 1
    flagged_for_human_review = any_conflict or has_review_vote or low_confidence_detected

    if policy == "strict_consensus":
        final_label = (
            decoded_r1 if (not any_conflict and not low_confidence_detected) else "REVIEW"
        )
    else:
        # majority_decided: if any REVIEW abstention appears or no 2/3 majority exists -> REVIEW.
        if has_review_vote or low_confidence_detected:
            final_label = "REVIEW"
        else:
            top_label, top_count = Counter(votes).most_common(1)[0]
            final_label = top_label if top_count >= 2 else "REVIEW"

    return {
        "blind_consensus_label": blind_consensus,
        "final_label": final_label,
        "final_label_policy": policy,
        "flags": {
            "r1_r2_consistent": r1_r2_consistent,
            "r1_r2_conflict": r1_r2_conflict,
            "same_slot_bias": same_slot_bias,
            "slot_a_bias": slot_a_bias,
            "slot_b_bias": slot_b_bias,
            "r3_conflict": r3_conflict,
            "r3_changed_from_blind_consensus": r3_changed_from_blind_consensus,
            "any_conflict": any_conflict,
            "has_review_vote": has_review_vote,
            "low_confidence_detected": low_confidence_detected,
            "flagged_for_human_review": flagged_for_human_review,
        },
    }


def _dedupe_strings(groups: Sequence[Sequence[str]]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for group in groups:
        for item in group:
            if item not in seen:
                seen.add(item)
                ordered.append(item)
    return ordered


def judge_single_item(
    record: Mapping[str, str],
    *,
    direction: str,
    mapping_r1: Mapping[str, str],
    provider: BaseJudgeProvider,
    policy: str = DEFAULT_FINAL_LABEL_POLICY,
    temperature: float = 0.0,
    seed: int | None = 42,
    max_tokens: int = 512,
    low_confidence_threshold: float | None = None,
) -> dict[str, Any]:
    """Run all three stateless judging rounds for one aligned translation record."""
    if direction not in DIRECTIONS:
        raise ValueError(f"unsupported direction {direction!r}")

    mapping_r2 = swap_mapping(mapping_r1)
    mapping_r3 = dict(mapping_r1)

    pair_r1 = present_blind_pair(record, mapping_r1)
    pair_r2 = present_blind_pair(record, mapping_r2)
    pair_r3 = present_blind_pair(record, mapping_r3)

    round_specs = (
        (
            "round_1",
            mapping_r1,
            build_blind_round_prompt(
                direction=direction,
                source=pair_r1["source"],
                candidate_a=pair_r1["candidate_A"],
                candidate_b=pair_r1["candidate_B"],
                round_number=1,
            ),
        ),
        (
            "round_2",
            mapping_r2,
            build_blind_round_prompt(
                direction=direction,
                source=pair_r2["source"],
                candidate_a=pair_r2["candidate_A"],
                candidate_b=pair_r2["candidate_B"],
                round_number=2,
            ),
        ),
        (
            "round_3",
            mapping_r3,
            build_reference_round_prompt(
                direction=direction,
                source=pair_r3["source"],
                reference=record["reference"],
                candidate_a=pair_r3["candidate_A"],
                candidate_b=pair_r3["candidate_B"],
            ),
        ),
    )

    raw_votes: dict[str, dict[str, Any]] = {}
    decoded_votes: dict[str, str] = {}
    all_source_facts: list[list[str]] = []
    all_critical_spans: list[list[str]] = []
    low_confidence_detected = False

    for round_key, mapping, (system_prompt, user_prompt) in round_specs:
        # Each call is completely stateless (fresh session per round).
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
        if _is_low_confidence(confidence, low_confidence_threshold):
            low_confidence_detected = True
        decoded_votes[round_key] = decoded
        all_source_facts.append(parsed["source_facts"])
        all_critical_spans.append(parsed["critical_spans"])
        raw_votes[round_key] = {
            "label": parsed["label"],
            "confidence": confidence,
            "decoded_route": decoded,
            "reason": parsed["reason"],
            "source_facts": parsed["source_facts"],
            "critical_spans": parsed["critical_spans"],
            "provider": response.provider,
            "model": response.model,
            "resolved_model": response.resolved_model,
            "created_at": response.created_at,
            "settings": response.settings,
            "usage": response.usage,
            "structured_override": response.structured_override,
            "raw_api_response": response.raw_api_response,
        }

    resolution = resolve_three_round_votes(
        raw_r1=raw_votes["round_1"]["label"],
        raw_r2=raw_votes["round_2"]["label"],
        raw_r3=raw_votes["round_3"]["label"],
        decoded_r1=decoded_votes["round_1"],
        decoded_r2=decoded_votes["round_2"],
        decoded_r3=decoded_votes["round_3"],
        policy=policy,
        low_confidence_detected=low_confidence_detected,
    )

    return {
        "schema_version": 1,
        "direction": direction,
        "id": record["id"],
        "prompt_version": PROMPT_VERSION,
        "pivot_en": record.get("pivot_en", ""),
        "has_pivot_en": bool(record.get("pivot_en", "").strip()),
        "source_facts": _dedupe_strings(all_source_facts),
        "critical_spans": _dedupe_strings(all_critical_spans),
        "hidden_mappings": {
            "round_1": dict(mapping_r1),
            "round_2": dict(mapping_r2),
            "round_3": dict(mapping_r3),
        },
        "raw_votes": raw_votes,
        "decoded_votes": decoded_votes,
        **resolution,
        "human_label": None,
        "resolution": None,
    }


def _count_labels(labels: Sequence[str]) -> dict[str, int]:
    counts = Counter(labels)
    return {label: counts.get(label, 0) for label in VALID_ROUTE_LABELS}


def summarize_direction_judgments(
    private_records: Sequence[Mapping[str, Any]],
    *,
    direction: str,
    provider_name: str,
    model_name: str,
    seed: int,
    policy: str,
    temperature: float,
    input_sha256: str,
    manifest_sha256: str | None,
    settings_sha256: str | None,
    evidence_status: str,
    sample_declaration: Mapping[str, Any],
    run_mode: str | None = None,
    input_price_per_1m: float | None = None,
    output_price_per_1m: float | None = None,
) -> dict[str, Any]:
    """Aggregate private three-round judgment records into a safe public summary."""
    total = len(private_records)
    if total == 0:
        raise ValueError("cannot summarize zero judgment records")

    resolved_models = sorted({
        str(rec["raw_votes"][rk]["resolved_model"])
        for rec in private_records
        for rk in ("round_1", "round_2", "round_3")
    })

    round_counts = {
        rk: _count_labels([rec["decoded_votes"][rk] for rec in private_records])
        for rk in ("round_1", "round_2", "round_3")
    }
    blind_counts = _count_labels([rec["blind_consensus_label"] for rec in private_records])
    final_counts = _count_labels([rec["final_label"] for rec in private_records])

    decided_count = final_counts["direct"] + final_counts["pivot"] + final_counts["TIE"]
    review_count = final_counts["REVIEW"]

    r1_r2_consistent = sum(1 for rec in private_records if rec["flags"]["r1_r2_consistent"])
    r1_r2_conflicts = [rec["id"] for rec in private_records if rec["flags"]["r1_r2_conflict"]]
    same_slot_bias = sum(1 for rec in private_records if rec["flags"]["same_slot_bias"])
    slot_a_bias = sum(1 for rec in private_records if rec["flags"]["slot_a_bias"])
    slot_b_bias = sum(1 for rec in private_records if rec["flags"]["slot_b_bias"])
    r3_conflicts = [rec["id"] for rec in private_records if rec["flags"]["r3_conflict"]]
    r3_changed_blind = sum(
        1 for rec in private_records if rec["flags"]["r3_changed_from_blind_consensus"]
    )
    any_conflict_count = sum(1 for rec in private_records if rec["flags"]["any_conflict"])
    review_vote_ids = [rec["id"] for rec in private_records if rec["flags"]["has_review_vote"]]
    flagged_ids = [rec["id"] for rec in private_records if rec["flags"]["flagged_for_human_review"]]
    pivot_en_available = sum(1 for rec in private_records if rec.get("has_pivot_en"))
    measured_usage = summarize_measured_usage(
        private_records,
        provider_name=provider_name,
        model_name=model_name,
        input_price_per_1m=input_price_per_1m,
        output_price_per_1m=output_price_per_1m,
    )

    return {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "evidence_status": evidence_status,
        "run_mode": run_mode,
        "direction": direction,
        "provenance": {
            "provider": provider_name,
            "model": model_name,
            "resolved_models": resolved_models,
            "prompt_version": PROMPT_VERSION,
            "seed": seed,
            "temperature": temperature,
            "final_label_policy": policy,
            "input_sha256": input_sha256,
            "manifest_sha256": manifest_sha256,
            "settings_sha256": settings_sha256,
        },
        "usage_and_cost": measured_usage,
        "sample": {
            "declared_at": sample_declaration["declared_at"],
            "sample_size": total,
            "selection_rule": sample_declaration["selection_rule"],
            "sampled_ids": [rec["id"] for rec in private_records],
            "pivot_en_available_count": pivot_en_available,
        },
        "round_decoded_counts": round_counts,
        "blind_consensus_counts": blind_counts,
        "final_label_counts": final_counts,
        "coverage": {
            "total_items": total,
            "decided_count": decided_count,
            "decided_fraction": round(decided_count / total, 6),
            "review_count": review_count,
            "review_fraction": round(review_count / total, 6),
            "tie_count": final_counts["TIE"],
            "tie_handling": "TIE is counted as a decision; REVIEW is counted as an abstention.",
        },
        "position_bias": {
            "r1_r2_consistent_count": r1_r2_consistent,
            "r1_r2_consistency_rate": round(r1_r2_consistent / total, 6),
            "r1_r2_conflict_count": len(r1_r2_conflicts),
            "same_slot_bias_count": same_slot_bias,
            "same_slot_bias_rate": round(same_slot_bias / total, 6),
            "slot_a_bias_count": slot_a_bias,
            "slot_b_bias_count": slot_b_bias,
        },
        "conflicts_and_flags": {
            "r3_conflict_count": len(r3_conflicts),
            "r3_changed_from_blind_consensus_count": r3_changed_blind,
            "any_conflict_count": any_conflict_count,
            "review_vote_item_count": len(review_vote_ids),
            "flagged_for_human_review_count": len(flagged_ids),
            "flagged_ids": flagged_ids,
            "r1_r2_conflict_ids": r1_r2_conflicts,
            "r3_conflict_ids": r3_conflicts,
            "review_vote_ids": review_vote_ids,
        },
    }


def _load_existing_journal(
    journal_path: Path,
    *,
    direction: str,
    prompt_version: str,
    expected_assignments: Mapping[str, Mapping[str, str]] | None = None,
) -> dict[str, dict[str, Any]]:
    if not journal_path.exists():
        return {}
    completed: dict[str, dict[str, Any]] = {}
    for line_number, line in enumerate(
        journal_path.read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{journal_path}:{line_number}: invalid JSON in journal") from exc
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"].strip():
            raise ValueError(f"{journal_path}:{line_number}: invalid journal record")
        item_id = row["id"]
        if item_id in completed:
            raise ValueError(f"{journal_path}:{line_number}: duplicate ID {item_id!r} in journal")
        if row.get("direction") != direction:
            raise ValueError(
                f"{journal_path}:{line_number}: direction {row.get('direction')!r} != {direction!r}"
            )
        if row.get("prompt_version") != prompt_version:
            raise ValueError(
                f"{journal_path}:{line_number}: prompt_version mismatch on resume"
            )
        hidden = row.get("hidden_mappings")
        if not isinstance(hidden, Mapping) or not isinstance(hidden.get("round_1"), Mapping) or not isinstance(hidden.get("round_2"), Mapping):
            raise ValueError(f"{journal_path}:{line_number}: missing hidden_mappings in journal")
        if dict(hidden["round_2"]) != swap_mapping(hidden["round_1"]):
            raise ValueError(
                f"{journal_path}:{line_number}: corrupted Round 2 swap mapping for ID {item_id!r}"
            )
        if expected_assignments is not None and item_id in expected_assignments:
            if dict(hidden["round_1"]) != dict(expected_assignments[item_id]):
                raise ValueError(
                    f"{journal_path}:{line_number}: blind A/B mapping mismatch on resume for ID {item_id!r}"
                )
        if row.get("final_label") not in VALID_ROUTE_LABELS:
            raise ValueError(
                f"{journal_path}:{line_number}: invalid or missing final_label for ID {item_id!r}"
            )
        decoded_votes = row.get("decoded_votes")
        raw_votes = row.get("raw_votes")
        flags = row.get("flags")
        if (
            not isinstance(decoded_votes, Mapping)
            or any(decoded_votes.get(rk) not in VALID_ROUTE_LABELS for rk in ("round_1", "round_2", "round_3"))
            or not isinstance(raw_votes, Mapping)
            or any(not isinstance(raw_votes.get(rk), Mapping) for rk in ("round_1", "round_2", "round_3"))
            or not isinstance(flags, Mapping)
        ):
            raise ValueError(
                f"{journal_path}:{line_number}: corrupted votes or flags structure for ID {item_id!r}"
            )
        completed[item_id] = row
    return completed


def run_three_round_evaluation(
    *,
    records: Sequence[Mapping[str, str]],
    direction: str,
    provider: BaseJudgeProvider,
    private_output_dir: Path,
    public_output_dir: Path = PUBLIC_OUTPUT_ROOT,
    public_allowed_root: Path | None = None,
    sample_size: int = 0,
    seed: int = 42,
    policy: str = DEFAULT_FINAL_LABEL_POLICY,
    temperature: float = 0.0,
    max_tokens: int = 512,
    input_sha256: str = "",
    manifest_sha256: str | None = None,
    settings_sha256: str | None = None,
    evidence_status: str = "fixture_or_development",
    run_mode: str | None = None,
    public_filename: str | None = None,
    confirm_full_run: bool = False,
    input_price_per_1m: float | None = None,
    output_price_per_1m: float | None = None,
    resume: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run or dry-run the three-round blind AI judging pipeline for one direction."""
    if direction not in DIRECTIONS:
        raise ValueError(f"unsupported direction {direction!r}")
    if policy not in FINAL_LABEL_POLICIES:
        raise ValueError(f"unsupported policy {policy!r}")
    if run_mode is not None and run_mode not in RUN_MODES:
        raise ValueError(f"unsupported run_mode {run_mode!r}; expected one of {RUN_MODES}")

    safe_private = ensure_private_directory(private_output_dir)
    safe_public = ensure_public_directory(
        public_output_dir, allowed_root=public_allowed_root
    )

    all_ids = [row["id"] for row in records]
    selected_ids = sample_frozen_ids(all_ids, sample_size, seed)
    by_id = {row["id"]: row for row in records}
    selected_records = [by_id[item_id] for item_id in selected_ids]

    if run_mode == "pilot":
        if len(selected_ids) > PILOT_MAX_ITEMS:
            raise ValueError(
                f"pilot run_mode cannot exceed {PILOT_MAX_ITEMS} items (got {len(selected_ids)})"
            )
        if len(all_ids) > PILOT_MAX_ITEMS and len(selected_ids) == len(all_ids):
            raise ValueError(
                "pilot run_mode requires an explicit small --sample-size (e.g., 10), not the full dataset"
            )
    elif run_mode == "full":
        if len(selected_ids) != len(all_ids):
            raise ValueError(
                f"full run_mode requires all {len(all_ids)} items (got sample_size={len(selected_ids)}); use --run-mode pilot for subsamples"
            )

    resolved_public_filename = (
        public_filename
        if public_filename is not None
        else ("pilot-judgments.json" if run_mode == "pilot" else "judgments.json")
    )
    if run_mode == "pilot" and resolved_public_filename == "judgments.json":
        raise ValueError(
            "pilot runs must never write to judgments.json; use pilot-judgments.json to keep pilot and full outputs strictly separated"
        )

    selection_rule = (
        "All aligned records in frozen order."
        if len(selected_ids) == len(all_ids)
        else f"Deterministic seeded sample of {len(selected_ids)}/{len(all_ids)} IDs (seed={seed}) in frozen order."
    )
    sample_declaration = build_sample_declaration(
        direction=direction,
        manifest_sha256=manifest_sha256,
        selected_ids=selected_ids,
        seed=seed,
        final_label_policy=policy,
        prompt_version=PROMPT_VERSION,
        selection_rule=selection_rule,
    )
    assignments = build_blind_assignments(direction, selected_ids, seed)
    slug = DIRECTION_SLUGS[direction]

    key_filename = f"{slug}-blind-key.json"
    candidate_key_path = safe_private / key_filename
    preserve_existing_key = False
    if resume and candidate_key_path.exists():
        existing_key = load_blind_key(candidate_key_path)
        if existing_key.get("direction") != direction:
            raise ValueError(
                f"{candidate_key_path}: blind key direction {existing_key.get('direction')!r} != {direction!r}"
            )
        existing_mappings = existing_key["mappings"]
        for item_id, expected_map in assignments.items():
            if item_id in existing_mappings and dict(existing_mappings[item_id]) != dict(expected_map):
                raise ValueError(
                    f"{candidate_key_path}: blind key mapping mismatch on resume for ID {item_id!r}"
                )
        if all(item_id in existing_mappings for item_id in selected_ids):
            preserve_existing_key = True

    if preserve_existing_key:
        key_path = candidate_key_path
    else:
        key_path = save_blind_key(
            safe_private,
            direction=direction,
            seed=seed,
            manifest_sha256=manifest_sha256,
            input_sha256=input_sha256,
            assignments=assignments,
            filename=key_filename,
        )

    journal_path = safe_private / f"{slug}-judgments.jsonl"
    completed = (
        _load_existing_journal(
            journal_path,
            direction=direction,
            prompt_version=PROMPT_VERSION,
            expected_assignments=assignments,
        )
        if resume
        else {}
    )
    remaining = [rec for rec in selected_records if rec["id"] not in completed]
    cost_estimate = estimate_run_cost(
        remaining,
        direction=direction,
        provider_name=provider.provider_name,
        model_name=provider.model,
        input_price_per_1m=input_price_per_1m,
        output_price_per_1m=output_price_per_1m,
    )
    requires_full_confirmation = (
        provider.provider_name != "mock"
        and (run_mode == "full" or len(selected_records) > PILOT_MAX_ITEMS)
    )

    if dry_run:
        return {
            "dry_run": True,
            "run_mode": run_mode,
            "evidence_status": evidence_status,
            "direction": direction,
            "provider": provider.provider_name,
            "model": provider.model,
            "sample_size": len(selected_records),
            "sampled_ids": list(selected_ids),
            "already_completed": len(completed),
            "remaining_items": len(remaining),
            "planned_api_calls": len(remaining) * 3,
            "request_delay_seconds": float(getattr(provider, "request_delay", 0.0)),
            "max_retry_wait_seconds": float(
                getattr(provider, "max_retry_wait_seconds", DEFAULT_MAX_RETRY_WAIT_SECONDS)
            ),
            "cost_estimate": cost_estimate,
            "requires_full_run_confirmation": requires_full_confirmation,
            "public_output_file": str(safe_public / resolved_public_filename),
            "blind_key_written": str(key_path),
            "seed": seed,
            "final_label_policy": policy,
        }

    if requires_full_confirmation and not confirm_full_run:
        raise ValueError(
            f"Refusing to launch live full/large evaluation ({len(selected_records)} items, "
            f"{len(remaining) * 3} planned API calls) without explicit --confirm-full-run approval. "
            "Run --dry-run or --run-mode pilot --sample-size 10 first."
        )

    if journal_path.exists() and not resume:
        raise ValueError(
            f"private journal already exists: {journal_path}; pass resume=True or choose a new private directory"
        )

    def _snapshot_completed_rows() -> list[dict[str, Any]]:
        selected_set = set(selected_ids)
        rows_out = [completed[i] for i in selected_ids if i in completed]
        rows_out.extend(row for i, row in completed.items() if i not in selected_set)
        return rows_out

    ordered_results: list[dict[str, Any]] = []
    for rec in selected_records:
        item_id = rec["id"]
        if item_id in completed:
            ordered_results.append(completed[item_id])
            continue
        item_result = judge_single_item(
            rec,
            direction=direction,
            mapping_r1=assignments[item_id],
            provider=provider,
            policy=policy,
            temperature=temperature,
            seed=seed,
            max_tokens=max_tokens,
        )
        completed[item_id] = item_result
        ordered_results.append(item_result)
        # Persist ALL completed records atomically so out-of-order resume never loses prior work.
        write_jsonl_safe(journal_path, _snapshot_completed_rows(), private=True)

    # Ensure journal is written even when all items came from resume.
    write_jsonl_safe(journal_path, _snapshot_completed_rows(), private=True)

    direction_summary = summarize_direction_judgments(
        ordered_results,
        direction=direction,
        provider_name=provider.provider_name,
        model_name=provider.model,
        seed=seed,
        policy=policy,
        temperature=temperature,
        input_sha256=input_sha256,
        manifest_sha256=manifest_sha256,
        settings_sha256=settings_sha256,
        evidence_status=evidence_status,
        sample_declaration=sample_declaration,
        run_mode=run_mode,
        input_price_per_1m=input_price_per_1m,
        output_price_per_1m=output_price_per_1m,
    )

    public_summary_path = safe_public / resolved_public_filename
    if public_summary_path.exists():
        existing_public = json.loads(public_summary_path.read_text(encoding="utf-8"))
        if not isinstance(existing_public, dict):
            raise ValueError(f"{public_summary_path}: expected JSON object")
        directions_map = dict(existing_public.get("directions") or {})
    else:
        directions_map = {}

    directions_map[direction] = direction_summary
    statuses = {
        str(entry.get("evidence_status"))
        for entry in directions_map.values()
        if isinstance(entry, Mapping) and entry.get("evidence_status")
    }
    overall_status = (
        next(iter(statuses))
        if len(statuses) == 1
        else ("mixed_statuses" if statuses else evidence_status)
    )
    public_payload = {
        "schema_version": 1,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "evidence_status": overall_status,
        "run_mode": run_mode,
        "prompt_version": PROMPT_VERSION,
        "directions": directions_map,
    }
    write_json_safe(public_summary_path, public_payload, private=False)
    return direction_summary


def main(argv: Sequence[str] | None = None) -> None:
    load_dotenv_if_present()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("translations", type=Path, help="Paired Direct/Pivot JSONL input.")
    parser.add_argument("--direction", choices=tuple(DIRECTIONS), required=True)
    parser.add_argument(
        "--provider",
        choices=("mock", "openai", "openrouter", "groq", "anthropic", "gemini", "jev"),
        default="mock",
    )
    parser.add_argument("--model", default="mock-judge-v1")
    parser.add_argument("--base-url", help="Optional custom endpoint URL.")
    parser.add_argument(
        "--run-mode",
        choices=RUN_MODES,
        default=None,
        help="Separate pilot (writes pilot-judgments.json) from full 1,012-item evaluation (writes judgments.json).",
    )
    parser.add_argument("--sample-size", type=int, default=0, help="0 uses all records.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--policy",
        choices=FINAL_LABEL_POLICIES,
        default=DEFAULT_FINAL_LABEL_POLICY,
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument(
        "--request-delay",
        type=float,
        default=None,
        help="Minimum seconds between consecutive live API requests (default: 4.5s for gemini, 0.0s otherwise).",
    )
    parser.add_argument(
        "--max-retry-wait",
        type=float,
        default=DEFAULT_MAX_RETRY_WAIT_SECONDS,
        help="Maximum wait in seconds for a server-provided 429 retry delay before stopping safely (default: 90s).",
    )
    parser.add_argument(
        "--input-price-per-1m",
        type=float,
        default=None,
        help="Optional USD per 1M input tokens override for cost estimation/reporting.",
    )
    parser.add_argument(
        "--output-price-per-1m",
        type=float,
        default=None,
        help="Optional USD per 1M output tokens override for cost estimation/reporting.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        help="Optional frozen devtest manifest (required for held-out evidence).",
    )
    parser.add_argument("--settings", type=Path, help="Run settings sidecar required with --manifest.")
    parser.add_argument(
        "--paired-forward",
        type=Path,
        help="Optional forward JSONL to verify exact source/reference swap for reverse runs.",
    )
    parser.add_argument(
        "--private-output-dir",
        type=Path,
        required=True,
        help="Private directory strictly outside Git for blind keys and raw votes.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PUBLIC_OUTPUT_ROOT,
        help="Safe public aggregate directory inside results/03-judging/.",
    )
    parser.add_argument(
        "--confirm-full-run",
        action="store_true",
        help="Explicit approval flag required before launching any live full/large evaluation.",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    try:
        records, input_sha = read_translation_records(args.translations)
        if args.direction == FORWARD and args.paired_forward is not None:
            raise ValueError("--paired-forward only applies to reverse judging")
        if args.paired_forward is not None:
            forward_records, _ = read_translation_records(args.paired_forward)
            validate_paired_directions(forward_records, records)

        manifest_sha = None
        settings_sha = None
        evidence_status = "fixture_or_development"
        run_mode = args.run_mode
        if args.manifest is not None:
            if args.settings is None:
                raise ValueError("--settings is required when --manifest is provided")
            manifest, manifest_sha = load_frozen_manifest(args.manifest)
            settings_path = absolute_without_symlinks(args.settings)
            settings = json.loads(settings_path.read_text(encoding="utf-8"))
            validate_against_manifest(
                records, manifest, manifest_sha, settings, args.direction, input_sha
            )
            settings_sha = sha256_file(settings_path)
            is_partial = 0 < args.sample_size < len(records)
            if run_mode is None:
                run_mode = "pilot" if is_partial else "full"
            evidence_status = "pilot" if run_mode == "pilot" else "held_out"
        elif args.settings is not None:
            raise ValueError("--settings requires --manifest")
        elif run_mode == "pilot":
            evidence_status = "pilot"

        provider_kwargs: dict[str, Any] = {}
        if args.provider == "gemini":
            resolved_delay = (
                DEFAULT_GEMINI_REQUEST_DELAY
                if args.request_delay is None
                else args.request_delay
            )
            provider_kwargs["request_delay"] = resolved_delay
            provider_kwargs["max_retry_wait_seconds"] = args.max_retry_wait
        provider = create_provider(
            args.provider,
            args.model,
            base_url=args.base_url,
            **provider_kwargs,
        )
        summary = run_three_round_evaluation(
            records=records,
            direction=args.direction,
            provider=provider,
            private_output_dir=args.private_output_dir,
            public_output_dir=args.output_dir,
            sample_size=args.sample_size,
            seed=args.seed,
            policy=args.policy,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            input_sha256=input_sha,
            manifest_sha256=manifest_sha,
            settings_sha256=settings_sha,
            evidence_status=evidence_status,
            run_mode=run_mode,
            confirm_full_run=args.confirm_full_run,
            input_price_per_1m=args.input_price_per_1m,
            output_price_per_1m=args.output_price_per_1m,
            resume=args.resume,
            dry_run=args.dry_run,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
