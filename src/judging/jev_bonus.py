"""Jev (TypeSafe AI System One) judging bonus: schema probe, confidence stats, and baseline comparison."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from .blinding import (
    VALID_ROUTE_LABELS,
    build_blind_assignments,
    sample_frozen_ids,
    save_blind_key,
    swap_mapping,
)
from .io_safety import (
    DIRECTION_SLUGS,
    DIRECTIONS,
    FORWARD,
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
from .prompts import PROMPT_VERSION, build_blind_round_prompt
from .providers import (
    TYPESAFE_SYSTEMONE_URL,
    JevTypeSafeProvider,
    TransportFn,
    load_dotenv_if_present,
)
from .three_round import (
    DEFAULT_FINAL_LABEL_POLICY,
    judge_single_item,
    summarize_direction_judgments,
)

JEV_STATUS_LEVELS = (
    "not_configured",
    "offline_tests_passed",
    "api_configured",
    "pilot_completed",
    "full_evaluation_completed",
)


def build_jev_status_report(
    *,
    offline_tests_passed: bool = False,
    pilot_completed: bool = False,
    full_evaluation_completed: bool = False,
    endpoint: str = TYPESAFE_SYSTEMONE_URL,
    model: str = "jev-latest",
) -> dict[str, Any]:
    """Produce an honest Jev bonus readiness/status report without exposing credentials."""
    api_configured = bool(os.environ.get("TYPESAFE_API_KEY", "").strip())
    if full_evaluation_completed:
        status = "full_evaluation_completed"
    elif pilot_completed:
        status = "pilot_completed"
    elif api_configured:
        status = "api_configured"
    elif offline_tests_passed:
        status = "offline_tests_passed"
    else:
        status = "not_configured"

    return {
        "schema_version": 1,
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "bonus": "Jev (TypeSafe AI System One)",
        "endpoint": endpoint,
        "model": model,
        "required_env_var": "TYPESAFE_API_KEY",
        "api_configured": api_configured,
        "offline_tests_passed": offline_tests_passed,
        "pilot_completed": pilot_completed,
        "full_evaluation_completed": full_evaluation_completed,
        "status": status,
        "valid_status_levels": list(JEV_STATUS_LEVELS),
    }


def _resolve_bonus_status(evidence_status: str, sample_size: int) -> str:
    if evidence_status == "held_out" and sample_size >= 1012:
        return "full_evaluation_completed"
    if evidence_status in ("pilot", "held_out"):
        return "pilot_completed"
    return "offline_tests_passed"


def probe_jev_schema(
    *,
    model: str = "jev-latest",
    base_url: str = TYPESAFE_SYSTEMONE_URL,
    review_confidence_threshold: float | None = None,
    timeout: float = 30.0,
    max_retries: int = 1,
    transport: TransportFn | None = None,
) -> dict[str, Any]:
    """Run a single synthetic one-item probe against TypeSafe AI System One.

    Verifies live endpoint connectivity and documented choice/probabilities/confidence
    schema without sending any gated FLORES+ text or logging TYPESAFE_API_KEY.
    """
    provider = JevTypeSafeProvider(
        model=model,
        base_url=base_url,
        review_confidence_threshold=review_confidence_threshold,
        timeout=timeout,
        max_retries=max_retries,
        transport=transport,
    )
    system_prompt, user_prompt = build_blind_round_prompt(
        direction=FORWARD,
        source="Poyezd soat 9 da ketadi.",
        candidate_a="Пойыз сағат 9-да жүреді.",
        candidate_b="Пойыз сағат 9-да кетеді.",
        round_number=1,
    )
    response = provider.judge(system_prompt, user_prompt)
    override = response.structured_override or {}
    raw_api = response.raw_api_response
    verdict = (raw_api.get("answers") or {}).get("verdict") or {}
    return {
        "schema_verified": True,
        "endpoint": base_url,
        "requested_model": model,
        "resolved_model": response.resolved_model,
        "created_at": response.created_at,
        "returned_top_level_keys": sorted(raw_api.keys()),
        "returned_verdict_keys": sorted(verdict.keys()) if isinstance(verdict, Mapping) else [],
        "raw_choice": override.get("raw_choice"),
        "final_label": override.get("label"),
        "has_confidence": isinstance(override.get("confidence"), (int, float)),
        "has_probabilities": isinstance(override.get("probabilities"), Mapping)
        and bool(override.get("probabilities")),
        "usage": response.usage,
    }


def _confidence_stats(values: Sequence[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "mean": None, "min": None, "max": None}
    return {
        "count": len(values),
        "mean": round(sum(values) / len(values), 6),
        "min": round(min(values), 6),
        "max": round(max(values), 6),
    }


def summarize_jev_confidence(private_records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate confidence and REVIEW probability metrics across Jev rounds."""
    all_conf: list[float] = []
    decided_conf: list[float] = []
    review_conf: list[float] = []
    review_probs: list[float] = []
    chosen_probs: list[float] = []
    native_review_calls = 0
    threshold_routed_calls = 0
    total_round_calls = 0

    for rec in private_records:
        raw_votes = rec.get("raw_votes") or {}
        for rk in ("round_1", "round_2", "round_3"):
            rv = raw_votes.get(rk)
            if not isinstance(rv, Mapping):
                continue
            total_round_calls += 1
            override = rv.get("structured_override") or {}
            raw_choice = override.get("raw_choice")
            final_lbl = override.get("label") or rv.get("label")
            if raw_choice == "REVIEW":
                native_review_calls += 1
            if override.get("routed_by_threshold"):
                threshold_routed_calls += 1

            conf = override.get("confidence")
            if isinstance(conf, (int, float)):
                c_val = float(conf)
                all_conf.append(c_val)
                if final_lbl == "REVIEW":
                    review_conf.append(c_val)
                else:
                    decided_conf.append(c_val)

            probs = override.get("probabilities")
            if isinstance(probs, Mapping):
                if isinstance(probs.get("REVIEW"), (int, float)):
                    review_probs.append(float(probs["REVIEW"]))
                if isinstance(raw_choice, str) and isinstance(probs.get(raw_choice), (int, float)):
                    chosen_probs.append(float(probs[raw_choice]))

    return {
        "total_round_calls": total_round_calls,
        "native_review_round_calls": native_review_calls,
        "threshold_routed_review_round_calls": threshold_routed_calls,
        "confidence_all_rounds": _confidence_stats(all_conf),
        "confidence_decided_rounds": _confidence_stats(decided_conf),
        "confidence_review_rounds": _confidence_stats(review_conf),
        "chosen_option_probability": _confidence_stats(chosen_probs),
        "review_option_probability": _confidence_stats(review_probs),
    }


def compare_jev_with_baseline(
    *,
    jev_decisions_by_id: Mapping[str, str],
    baseline_decisions_by_id: Mapping[str, str],
) -> dict[str, Any]:
    """Compare Jev decoded decisions against a baseline LLM judge via Cohen's Kappa."""
    shared_ids = [i for i in jev_decisions_by_id if i in baseline_decisions_by_id]
    jev_only_count = sum(1 for i in jev_decisions_by_id if i not in baseline_decisions_by_id)
    baseline_only_count = sum(1 for i in baseline_decisions_by_id if i not in jev_decisions_by_id)
    jev_vec = [jev_decisions_by_id[i] for i in shared_ids]
    base_vec = [baseline_decisions_by_id[i] for i in shared_ids]

    agreement = compute_cohens_kappa(
        base_vec,
        jev_vec,
        item_ids=shared_ids,
        rater1_name="baseline_llm",
        rater2_name="jev",
    )
    total = len(shared_ids)
    base_counts = Counter(base_vec)
    jev_counts = Counter(jev_vec)
    return {
        "overlapping_item_count": total,
        "jev_only_count": jev_only_count,
        "baseline_only_count": baseline_only_count,
        "baseline_review_rate": round(base_counts.get("REVIEW", 0) / total, 6) if total else None,
        "jev_review_rate": round(jev_counts.get("REVIEW", 0) / total, 6) if total else None,
        "baseline_label_counts": {lbl: base_counts.get(lbl, 0) for lbl in VALID_ROUTE_LABELS},
        "jev_label_counts": {lbl: jev_counts.get(lbl, 0) for lbl in VALID_ROUTE_LABELS},
        "agreement": agreement,
    }


def _load_journal_map(
    path: Path,
    direction: str,
    *,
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
            raise ValueError(f"{path}:{line_no}: corrupted JSON in Jev journal") from exc
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"].strip():
            raise ValueError(f"{path}:{line_no}: invalid Jev journal row")
        item_id = row["id"]
        if item_id in completed:
            raise ValueError(f"{path}:{line_no}: duplicate ID {item_id!r} in Jev journal")
        if row.get("direction") != direction:
            raise ValueError(
                f"{path}:{line_no}: direction {row.get('direction')!r} != {direction!r}"
            )
        if row.get("prompt_version") != PROMPT_VERSION:
            raise ValueError(f"{path}:{line_no}: prompt_version mismatch in Jev journal")
        if row.get("final_label") not in VALID_ROUTE_LABELS:
            raise ValueError(f"{path}:{line_no}: invalid final_label in Jev journal")
        hidden = row.get("hidden_mappings")
        if (
            not isinstance(hidden, Mapping)
            or not isinstance(hidden.get("round_1"), Mapping)
            or not isinstance(hidden.get("round_2"), Mapping)
        ):
            raise ValueError(f"{path}:{line_no}: missing hidden_mappings in Jev journal")
        if dict(hidden["round_2"]) != swap_mapping(hidden["round_1"]):
            raise ValueError(
                f"{path}:{line_no}: corrupted Round 2 swap mapping for ID {item_id!r}"
            )
        if expected_assignments is not None and item_id in expected_assignments:
            if dict(hidden["round_1"]) != dict(expected_assignments[item_id]):
                raise ValueError(
                    f"{path}:{line_no}: blind mapping mismatch on resume for ID {item_id!r}"
                )
        completed[item_id] = row
    return completed


def run_jev_evaluation(
    *,
    records: Sequence[Mapping[str, str]],
    direction: str,
    private_output_dir: Path,
    public_output_dir: Path = PUBLIC_OUTPUT_ROOT,
    public_allowed_root: Path | None = None,
    model: str = "jev-latest",
    base_url: str = TYPESAFE_SYSTEMONE_URL,
    review_confidence_threshold: float | None = None,
    sample_size: int = 0,
    seed: int = 42,
    policy: str = DEFAULT_FINAL_LABEL_POLICY,
    input_sha256: str = "",
    manifest_sha256: str | None = None,
    settings_sha256: str | None = None,
    baseline_journal_path: Path | None = None,
    evidence_status: str = "fixture_or_development",
    timeout: float = 60.0,
    max_retries: int = 3,
    transport: TransportFn | None = None,
    resume: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run three-round blind evaluation with Jev (TypeSafe AI) and compare with baseline."""
    if direction not in DIRECTIONS:
        raise ValueError(f"unsupported direction {direction!r}")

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
        filename=f"{slug}-jev-blind-key.json",
    )

    journal_path = safe_private / f"{slug}-jev-judgments.jsonl"
    completed = (
        _load_journal_map(journal_path, direction, expected_assignments=assignments)
        if resume
        else {}
    )
    remaining = [rec for rec in selected_records if rec["id"] not in completed]

    if dry_run:
        return {
            "dry_run": True,
            "direction": direction,
            "provider": "jev",
            "endpoint": base_url,
            "model": model,
            "required_env_var": "TYPESAFE_API_KEY",
            "api_configured": bool(os.environ.get("TYPESAFE_API_KEY", "").strip()),
            "review_confidence_threshold": review_confidence_threshold,
            "sample_size": len(selected_records),
            "already_completed": len(completed),
            "remaining_items": len(remaining),
            "planned_api_calls": len(remaining) * 3,
            "blind_key_written": str(key_path),
            "seed": seed,
        }

    if journal_path.exists() and not resume:
        raise ValueError(
            f"private Jev journal already exists: {journal_path}; pass resume=True or pick a new directory"
        )

    provider = JevTypeSafeProvider(
        model=model,
        base_url=base_url,
        review_confidence_threshold=review_confidence_threshold,
        timeout=timeout,
        max_retries=max_retries,
        transport=transport,
    )

    def _snapshot_completed() -> list[dict[str, Any]]:
        selected_set = set(selected_ids)
        rows_out = [completed[i] for i in selected_ids if i in completed]
        rows_out.extend(r for i, r in completed.items() if i not in selected_set)
        return rows_out

    ordered_results: list[dict[str, Any]] = []
    for rec in selected_records:
        item_id = rec["id"]
        if item_id in completed:
            ordered_results.append(completed[item_id])
            continue
        item_res = judge_single_item(
            rec,
            direction=direction,
            mapping_r1=assignments[item_id],
            provider=provider,
            policy=policy,
            temperature=0.0,
            seed=seed,
        )
        completed[item_id] = item_res
        ordered_results.append(item_res)
        write_jsonl_safe(journal_path, _snapshot_completed(), private=True)
    write_jsonl_safe(journal_path, _snapshot_completed(), private=True)

    selection_rule = (
        "All aligned records in frozen order."
        if len(selected_ids) == len(all_ids)
        else f"Deterministic seeded sample of {len(selected_ids)}/{len(all_ids)} IDs (seed={seed}) in frozen order."
    )
    sample_decl = {
        "declared_at": datetime.now(timezone.utc).isoformat(),
        "selection_rule": selection_rule,
    }
    three_round_summary = summarize_direction_judgments(
        ordered_results,
        direction=direction,
        provider_name="jev",
        model_name=model,
        seed=seed,
        policy=policy,
        temperature=0.0,
        input_sha256=input_sha256,
        manifest_sha256=manifest_sha256,
        settings_sha256=settings_sha256,
        evidence_status=evidence_status,
        sample_declaration=sample_decl,
    )
    confidence_summary = summarize_jev_confidence(ordered_results)

    baseline_comparison: dict[str, Any] | None = None
    if baseline_journal_path is not None:
        base_map = _load_journal_map(absolute_without_symlinks(baseline_journal_path), direction)
        baseline_comparison = compare_jev_with_baseline(
            jev_decisions_by_id={r["id"]: r["final_label"] for r in ordered_results},
            baseline_decisions_by_id={k: v["final_label"] for k, v in base_map.items()},
        )

    direction_payload = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "evidence_status": evidence_status,
        "bonus_status": _resolve_bonus_status(evidence_status, len(ordered_results)),
        "direction": direction,
        "endpoint": base_url,
        "review_confidence_threshold": review_confidence_threshold,
        "three_round_summary": three_round_summary,
        "jev_confidence_and_review": confidence_summary,
        "comparison_with_baseline_llm": baseline_comparison,
    }

    public_path = safe_public / "jev.json"
    if public_path.exists():
        existing = json.loads(public_path.read_text(encoding="utf-8"))
        directions_map = dict(existing.get("directions") or {}) if isinstance(existing, dict) else {}
    else:
        directions_map = {}

    directions_map[direction] = direction_payload
    write_json_safe(
        public_path,
        {
            "schema_version": 1,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "endpoint": base_url,
            "prompt_version": PROMPT_VERSION,
            "directions": directions_map,
        },
        private=False,
    )
    return direction_payload


def main(argv: Sequence[str] | None = None) -> None:
    load_dotenv_if_present()
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    probe_p = subparsers.add_parser(
        "probe",
        help="Run a one-item live schema verification against TypeSafe AI System One.",
    )
    probe_p.add_argument("--model", default="jev-latest")
    probe_p.add_argument("--base-url", default=TYPESAFE_SYSTEMONE_URL)
    probe_p.add_argument("--review-threshold", type=float)

    run_p = subparsers.add_parser("run", help="Run three-round blind Jev evaluation.")
    run_p.add_argument("translations", type=Path)
    run_p.add_argument("--direction", choices=tuple(DIRECTIONS), required=True)
    run_p.add_argument("--model", default="jev-latest")
    run_p.add_argument("--base-url", default=TYPESAFE_SYSTEMONE_URL)
    run_p.add_argument("--review-threshold", type=float)
    run_p.add_argument("--sample-size", type=int, default=0)
    run_p.add_argument("--seed", type=int, default=42)
    run_p.add_argument("--manifest", type=Path)
    run_p.add_argument("--settings", type=Path)
    run_p.add_argument("--baseline-journal", type=Path)
    run_p.add_argument("--private-output-dir", type=Path, required=True)
    run_p.add_argument("--output-dir", type=Path, default=PUBLIC_OUTPUT_ROOT)
    run_p.add_argument("--resume", action="store_true")
    run_p.add_argument("--dry-run", action="store_true")

    args = parser.parse_args(argv)
    try:
        if args.command == "probe":
            result = probe_jev_schema(
                model=args.model,
                base_url=args.base_url,
                review_confidence_threshold=args.review_threshold,
            )
        else:
            records, input_sha = read_translation_records(args.translations)
            manifest_sha = None
            settings_sha = None
            evidence_status = "fixture_or_development"
            if args.manifest is not None:
                if args.settings is None:
                    raise ValueError("--settings is required with --manifest")
                manifest, manifest_sha = load_frozen_manifest(args.manifest)
                settings_path = absolute_without_symlinks(args.settings)
                settings = json.loads(settings_path.read_text(encoding="utf-8"))
                validate_against_manifest(
                    records, manifest, manifest_sha, settings, args.direction, input_sha
                )
                settings_sha = sha256_file(settings_path)
                evidence_status = "held_out"

            result = run_jev_evaluation(
                records=records,
                direction=args.direction,
                private_output_dir=args.private_output_dir,
                public_output_dir=args.output_dir,
                model=args.model,
                base_url=args.base_url,
                review_confidence_threshold=args.review_threshold,
                sample_size=args.sample_size,
                seed=args.seed,
                input_sha256=input_sha,
                manifest_sha256=manifest_sha,
                settings_sha256=settings_sha,
                baseline_journal_path=args.baseline_journal,
                evidence_status=evidence_status,
                resume=args.resume,
                dry_run=args.dry_run,
            )
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")

    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
