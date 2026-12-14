"""Independent blind bilingual human evaluation export and import tooling."""

from __future__ import annotations

import argparse
import csv
import io
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from .blinding import (
    VALID_RAW_LABELS,
    build_blind_assignments,
    decode_vote,
    load_blind_key,
    present_blind_pair,
    sample_frozen_ids,
    save_blind_key,
)
from .io_safety import (
    DIRECTION_SLUGS,
    DIRECTIONS,
    absolute_without_symlinks,
    ensure_private_directory,
    read_translation_records,
    sha256_file,
    write_json_safe,
    write_jsonl_safe,
    write_text_safe,
)

WORKSHEET_COLUMNS = (
    "direction",
    "id",
    "source",
    "candidate_A",
    "candidate_B",
    "human_label",
    "notes",
)


def export_blind_worksheets(
    *,
    records: Sequence[Mapping[str, str]],
    direction: str,
    private_output_dir: Path,
    blind_key_path: Path | None = None,
    selected_ids: Sequence[str] | None = None,
    sample_size: int = 0,
    seed: int = 42,
    input_sha256: str = "",
    manifest_sha256: str | None = None,
    formats: Sequence[str] = ("csv", "jsonl"),
) -> dict[str, Any]:
    """Export strictly blind human evaluation worksheets outside Git.

    Hides route identities (Direct vs. Pivot) and AI judgments completely.
    Reviewers see only direction, id, source, candidate_A, and candidate_B,
    and fill human_label with A, B, TIE, or REVIEW.
    """
    if direction not in DIRECTIONS:
        raise ValueError(f"unsupported direction {direction!r}")
    valid_formats = {"csv", "jsonl"}
    requested_formats = tuple(fmt.lower() for fmt in formats)
    if not requested_formats or any(fmt not in valid_formats for fmt in requested_formats):
        raise ValueError(f"formats must be a nonempty subset of {sorted(valid_formats)}")

    safe_private = ensure_private_directory(private_output_dir)
    slug = DIRECTION_SLUGS[direction]
    by_id = {row["id"]: row for row in records}

    if blind_key_path is not None:
        key_data = load_blind_key(blind_key_path)
        if key_data["direction"] != direction:
            raise ValueError(
                f"blind key direction {key_data['direction']!r} != requested {direction!r}"
            )
        assignments = key_data["mappings"]
        key_file = absolute_without_symlinks(blind_key_path)
        target_ids = list(selected_ids) if selected_ids is not None else list(assignments.keys())
        missing_in_key = [i for i in target_ids if i not in assignments]
        if missing_in_key:
            raise ValueError(f"IDs missing from blind key: {missing_in_key[:5]}")
    else:
        all_ids = [row["id"] for row in records]
        target_ids = (
            list(selected_ids)
            if selected_ids is not None
            else sample_frozen_ids(all_ids, sample_size, seed)
        )
        assignments = build_blind_assignments(direction, target_ids, seed)
        key_file = save_blind_key(
            safe_private,
            direction=direction,
            seed=seed,
            manifest_sha256=manifest_sha256,
            input_sha256=input_sha256,
            assignments=assignments,
            filename=f"{slug}-human-blind-key.json",
        )

    missing_records = [i for i in target_ids if i not in by_id]
    if missing_records:
        raise ValueError(f"IDs missing from translation records: {missing_records[:5]}")

    rows: list[dict[str, str]] = []
    for item_id in target_ids:
        pair = present_blind_pair(by_id[item_id], assignments[item_id])
        rows.append({
            "direction": direction,
            "id": pair["id"],
            "source": pair["source"],
            "candidate_A": pair["candidate_A"],
            "candidate_B": pair["candidate_B"],
            "human_label": "",
            "notes": "",
        })

    written: dict[str, str] = {}
    if "csv" in requested_formats:
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(WORKSHEET_COLUMNS), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        csv_path = write_text_safe(
            safe_private / f"{slug}-human-worksheet.csv",
            buf.getvalue(),
            private=True,
        )
        written["csv"] = str(csv_path)

    if "jsonl" in requested_formats:
        jsonl_path = write_jsonl_safe(
            safe_private / f"{slug}-human-worksheet.jsonl",
            rows,
            private=True,
        )
        written["jsonl"] = str(jsonl_path)

    return {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "direction": direction,
        "item_count": len(rows),
        "blind_key_path": str(key_file),
        "worksheets": written,
        "allowed_labels": list(VALID_RAW_LABELS),
    }


def _read_completed_worksheet(path: Path) -> list[dict[str, str]]:
    safe_path = absolute_without_symlinks(path)
    suffix = safe_path.suffix.lower()
    if suffix == ".csv":
        with safe_path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames is None:
                raise ValueError(f"{path}: CSV has no header")
            missing_cols = {"id", "human_label"} - set(reader.fieldnames)
            if missing_cols:
                raise ValueError(f"{path}: CSV missing required columns {sorted(missing_cols)}")
            return [dict(row) for row in reader]

    if suffix == ".jsonl":
        rows: list[dict[str, str]] = []
        for line_no, raw_line in enumerate(
            safe_path.read_text(encoding="utf-8-sig").splitlines(), 1
        ):
            if not raw_line.strip():
                continue
            try:
                item = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON") from exc
            if not isinstance(item, dict):
                raise ValueError(f"{path}:{line_no}: expected JSON object")
            rows.append({str(k): "" if v is None else str(v) for k, v in item.items()})
        return rows

    raise ValueError(f"{path}: unsupported worksheet format {suffix!r}; use .csv or .jsonl")


def _resolve_multi_reviewer_consensus(
    labels: Sequence[str],
    *,
    policy: str = "strict_or_majority",
) -> tuple[str, bool]:
    """Combine independent bilingual reviewer decisions for one item.

    Returns (consensus_label, had_conflict).
    - Single reviewer -> their decision directly (no conflict).
    - Multiple reviewers:
      - If all agree -> that decision (no conflict).
      - Otherwise conflict=True; if any REVIEW -> REVIEW; else strict majority if > 50%,
        otherwise REVIEW.
    """
    if not labels:
        raise ValueError("cannot resolve empty reviewer labels")
    if len(labels) == 1:
        return labels[0], False
    if len(set(labels)) == 1:
        return labels[0], False

    if policy == "strict_unanimous":
        return "REVIEW", True

    if "REVIEW" in labels:
        return "REVIEW", True
    top_label, top_count = Counter(labels).most_common(1)[0]
    if top_count > len(labels) / 2:
        return top_label, True
    return "REVIEW", True


def import_human_worksheets(
    *,
    worksheet_paths: Sequence[Path],
    blind_key_path: Path,
    direction: str,
    private_output_dir: Path,
    reviewer_ids: Sequence[str] | None = None,
    require_complete: bool = True,
    consensus_policy: str = "strict_or_majority",
) -> dict[str, Any]:
    """Validate completed blind human worksheets, decode with blind key, and store privately."""
    if direction not in DIRECTIONS:
        raise ValueError(f"unsupported direction {direction!r}")
    if not worksheet_paths:
        raise ValueError("at least one completed worksheet path is required")
    if consensus_policy not in ("strict_or_majority", "strict_unanimous"):
        raise ValueError(f"unsupported consensus_policy {consensus_policy!r}")

    if reviewer_ids is not None:
        if len(reviewer_ids) != len(worksheet_paths):
            raise ValueError("reviewer_ids count must match worksheet_paths count")
        if len(set(reviewer_ids)) != len(reviewer_ids):
            raise ValueError("reviewer_ids must be unique")
        names = list(reviewer_ids)
    else:
        names = [f"reviewer_{i + 1}" for i in range(len(worksheet_paths))]

    key_data = load_blind_key(blind_key_path)
    if key_data["direction"] != direction:
        raise ValueError(
            f"blind key direction {key_data['direction']!r} != requested {direction!r}"
        )
    mappings: dict[str, dict[str, str]] = key_data["mappings"]
    key_sha = sha256_file(absolute_without_symlinks(blind_key_path))

    safe_private = ensure_private_directory(private_output_dir)

    per_reviewer_raw: dict[str, dict[str, dict[str, str]]] = {}
    per_reviewer_decoded: dict[str, dict[str, str]] = {}

    for reviewer_name, ws_path in zip(names, worksheet_paths, strict=True):
        rows = _read_completed_worksheet(ws_path)
        if not rows:
            raise ValueError(f"{ws_path}: worksheet contains no rows")

        seen: set[str] = set()
        raw_map: dict[str, dict[str, str]] = {}
        decoded_map: dict[str, str] = {}

        for row_idx, row in enumerate(rows, 1):
            row_dir = (row.get("direction") or direction).strip()
            if row_dir != direction:
                raise ValueError(
                    f"{ws_path}: row {row_idx} direction {row_dir!r} != {direction!r}"
                )
            item_id = (row.get("id") or "").strip()
            if not item_id:
                raise ValueError(f"{ws_path}: row {row_idx} missing id")
            if item_id in seen:
                raise ValueError(f"{ws_path}: duplicate ID {item_id!r}")
            if item_id not in mappings:
                raise ValueError(f"{ws_path}: unknown ID {item_id!r} not in blind key")
            seen.add(item_id)

            raw_label = (row.get("human_label") or "").strip().upper()
            if not raw_label:
                raise ValueError(
                    f"{ws_path}: missing human_label for ID {item_id!r}"
                )
            if raw_label not in VALID_RAW_LABELS:
                raise ValueError(
                    f"{ws_path}: invalid human_label {raw_label!r} for ID {item_id!r}; "
                    f"expected one of {VALID_RAW_LABELS}"
                )

            decoded = decode_vote(raw_label, mappings[item_id])
            raw_map[item_id] = {
                "raw_label": raw_label,
                "decoded_route": decoded,
                "notes": (row.get("notes") or "").strip(),
            }
            decoded_map[item_id] = decoded

        if require_complete:
            missing_ids = [i for i in mappings if i not in seen]
            if missing_ids:
                raise ValueError(
                    f"{ws_path}: incomplete worksheet; missing {len(missing_ids)} IDs "
                    f"(first missing: {missing_ids[:5]})"
                )

        per_reviewer_raw[reviewer_name] = raw_map
        per_reviewer_decoded[reviewer_name] = decoded_map

    # Preserve blind-key ordering for consensus decisions.
    all_annotated_ids = [
        item_id
        for item_id in mappings
        if any(item_id in rmap for rmap in per_reviewer_decoded.values())
    ]
    consensus_decisions: dict[str, str] = {}
    reviewer_conflict_ids: list[str] = []
    for item_id in all_annotated_ids:
        item_labels = [
            per_reviewer_decoded[rname][item_id]
            for rname in names
            if item_id in per_reviewer_decoded[rname]
        ]
        label, conflict = _resolve_multi_reviewer_consensus(
            item_labels, policy=consensus_policy
        )
        consensus_decisions[item_id] = label
        if conflict:
            reviewer_conflict_ids.append(item_id)

    slug = DIRECTION_SLUGS[direction]
    payload = {
        "schema_version": 1,
        "imported_at": datetime.now(timezone.utc).isoformat(),
        "direction": direction,
        "blind_key_sha256": key_sha,
        "reviewer_ids": names,
        "consensus_policy": consensus_policy,
        "annotated_item_count": len(all_annotated_ids),
        "reviewer_conflict_ids": reviewer_conflict_ids,
        "consensus_decisions": consensus_decisions,
        "per_reviewer_decisions": per_reviewer_decoded,
        "per_reviewer_records": per_reviewer_raw,
    }
    out_path = write_json_safe(
        safe_private / f"{slug}-human-decoded.json",
        payload,
        private=True,
    )
    return {
        "direction": direction,
        "decoded_path": str(out_path),
        "reviewer_ids": names,
        "annotated_item_count": len(all_annotated_ids),
        "reviewer_conflict_count": len(reviewer_conflict_ids),
        "consensus_label_counts": dict(Counter(consensus_decisions.values())),
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    exp = subparsers.add_parser("export", help="Export blind human evaluation worksheets.")
    exp.add_argument("translations", type=Path)
    exp.add_argument("--direction", choices=tuple(DIRECTIONS), required=True)
    exp.add_argument("--private-output-dir", type=Path, required=True)
    exp.add_argument("--blind-key", type=Path, help="Optional existing blind-key.json to reuse.")
    exp.add_argument("--sample-size", type=int, default=0)
    exp.add_argument("--seed", type=int, default=42)
    exp.add_argument(
        "--format",
        dest="formats",
        action="append",
        choices=("csv", "jsonl"),
        help="Output format(s); defaults to both csv and jsonl.",
    )

    imp = subparsers.add_parser("import", help="Validate and decode completed worksheets.")
    imp.add_argument("worksheets", nargs="+", type=Path)
    imp.add_argument("--direction", choices=tuple(DIRECTIONS), required=True)
    imp.add_argument("--blind-key", type=Path, required=True)
    imp.add_argument("--private-output-dir", type=Path, required=True)
    imp.add_argument("--reviewer-id", dest="reviewer_ids", action="append")
    imp.add_argument("--allow-partial", action="store_true")
    imp.add_argument(
        "--consensus-policy",
        choices=("strict_or_majority", "strict_unanimous"),
        default="strict_or_majority",
    )

    args = parser.parse_args(argv)
    try:
        if args.command == "export":
            records, input_sha = read_translation_records(args.translations)
            result = export_blind_worksheets(
                records=records,
                direction=args.direction,
                private_output_dir=args.private_output_dir,
                blind_key_path=args.blind_key,
                sample_size=args.sample_size,
                seed=args.seed,
                input_sha256=input_sha,
                formats=args.formats or ("csv", "jsonl"),
            )
        else:
            result = import_human_worksheets(
                worksheet_paths=args.worksheets,
                blind_key_path=args.blind_key,
                direction=args.direction,
                private_output_dir=args.private_output_dir,
                reviewer_ids=args.reviewer_ids,
                require_complete=not args.allow_partial,
                consensus_policy=args.consensus_policy,
            )
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")

    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
