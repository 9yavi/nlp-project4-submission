"""Deterministic held-out sampling, blind A/B assignment, and vote decoding."""

from __future__ import annotations

import hashlib
import json
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from .io_safety import (
    DIRECTIONS,
    absolute_without_symlinks,
    ensure_private_directory,
    write_json_safe,
)

ROUTES = ("direct", "pivot")
VALID_RAW_LABELS = ("A", "B", "TIE", "REVIEW")
VALID_ROUTE_LABELS = ("direct", "pivot", "TIE", "REVIEW")


def _deterministic_int_seed(*parts: object) -> int:
    joined = "|".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(joined).digest()[:8], "big")


def sample_frozen_ids(
    ids: Sequence[str],
    sample_size: int,
    seed: int,
) -> list[str]:
    """Deterministically sample frozen IDs and return them in frozen manifest order.

    ``sample_size == 0`` selects all IDs.
    """
    if not ids:
        raise ValueError("cannot sample from an empty ID list")
    if len(set(ids)) != len(ids):
        raise ValueError("ID list must contain unique IDs")
    if sample_size < 0 or sample_size > len(ids):
        raise ValueError(
            f"sample_size must be between 0 and {len(ids)}, got {sample_size}"
        )
    if sample_size == 0 or sample_size == len(ids):
        return list(ids)

    rng = random.Random(_deterministic_int_seed("sample", seed, len(ids)))
    chosen = set(rng.sample(list(ids), sample_size))
    return [item_id for item_id in ids if item_id in chosen]


def build_blind_assignments(
    direction: str,
    ids: Sequence[str],
    seed: int,
) -> dict[str, dict[str, str]]:
    """Assign each (direction, id) a deterministic blind A/B <-> direct/pivot mapping."""
    if direction not in DIRECTIONS:
        raise ValueError(f"unsupported direction {direction!r}")
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("ids must be a nonempty sequence of unique IDs")

    assignments: dict[str, dict[str, str]] = {}
    for item_id in ids:
        rng = random.Random(_deterministic_int_seed("blind-ab", direction, seed, item_id))
        if rng.random() < 0.5:
            assignments[item_id] = {"A": "direct", "B": "pivot"}
        else:
            assignments[item_id] = {"A": "pivot", "B": "direct"}
    return assignments


def swap_mapping(mapping: Mapping[str, str]) -> dict[str, str]:
    """Return the Round 2 A/B-swapped mapping."""
    _validate_mapping(mapping)
    return {"A": mapping["B"], "B": mapping["A"]}


def _validate_mapping(mapping: Mapping[str, str]) -> None:
    if set(mapping.keys()) != {"A", "B"} or set(mapping.values()) != set(ROUTES):
        raise ValueError(
            f"invalid blind A/B mapping {dict(mapping)!r}; expected A/B -> direct/pivot"
        )


def present_blind_pair(
    record: Mapping[str, str],
    mapping: Mapping[str, str],
) -> dict[str, str]:
    """Build an anonymous A/B presentation without exposing system identities."""
    _validate_mapping(mapping)
    return {
        "id": record["id"],
        "source": record["source"],
        "candidate_A": record[mapping["A"]],
        "candidate_B": record[mapping["B"]],
    }


def decode_vote(raw_label: str, mapping: Mapping[str, str]) -> str:
    """Decode a blind A/B/TIE/REVIEW label into direct/pivot/TIE/REVIEW."""
    _validate_mapping(mapping)
    if not isinstance(raw_label, str):
        raise ValueError(f"vote label must be a string, got {type(raw_label).__name__}")
    normalized = raw_label.strip().upper()
    if normalized not in VALID_RAW_LABELS:
        raise ValueError(
            f"invalid vote label {raw_label!r}; expected one of {VALID_RAW_LABELS}"
        )
    if normalized in ("A", "B"):
        return mapping[normalized]
    return normalized


def save_blind_key(
    private_dir: Path,
    *,
    direction: str,
    seed: int,
    manifest_sha256: str | None,
    input_sha256: str,
    assignments: Mapping[str, Mapping[str, str]],
    filename: str = "blind-key.json",
) -> Path:
    """Persist the blind A/B identity mapping strictly outside Git."""
    if direction not in DIRECTIONS:
        raise ValueError(f"unsupported direction {direction!r}")
    safe_dir = ensure_private_directory(private_dir)
    for item_id, mapping in assignments.items():
        if not isinstance(item_id, str) or not item_id.strip():
            raise ValueError(f"invalid ID in assignments: {item_id!r}")
        _validate_mapping(mapping)

    payload = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "direction": direction,
        "seed": seed,
        "manifest_sha256": manifest_sha256,
        "input_sha256": input_sha256,
        "item_count": len(assignments),
        "mappings": {item_id: dict(mapping) for item_id, mapping in assignments.items()},
    }
    return write_json_safe(safe_dir / filename, payload, private=True)


def load_blind_key(path: Path) -> dict[str, Any]:
    """Load and validate a private blind A/B key JSON file."""
    key_path = absolute_without_symlinks(path)
    data = json.loads(key_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("direction") not in DIRECTIONS:
        raise ValueError(f"{path}: invalid blind key payload")
    mappings = data.get("mappings")
    if not isinstance(mappings, dict) or not mappings:
        raise ValueError(f"{path}: blind key has no mappings")
    for item_id, mapping in mappings.items():
        if not isinstance(item_id, str) or not isinstance(mapping, Mapping):
            raise ValueError(f"{path}: invalid mapping entry for {item_id!r}")
        _validate_mapping(mapping)
    return data


def build_sample_declaration(
    *,
    direction: str,
    manifest_sha256: str | None,
    selected_ids: Sequence[str],
    seed: int,
    final_label_policy: str,
    prompt_version: str,
    selection_rule: str,
) -> dict[str, Any]:
    """Build a safe, pre-registered public sample declaration (no text or blind keys)."""
    if direction not in DIRECTIONS:
        raise ValueError(f"unsupported direction {direction!r}")
    if not selected_ids or len(set(selected_ids)) != len(selected_ids):
        raise ValueError("selected_ids must be nonempty and unique")
    if not final_label_policy.strip():
        raise ValueError("final_label_policy must be nonempty")

    return {
        "schema_version": 1,
        "declared_at": datetime.now(timezone.utc).isoformat(),
        "direction": direction,
        "manifest_sha256": manifest_sha256,
        "seed": seed,
        "sample_size": len(selected_ids),
        "selection_rule": selection_rule,
        "final_label_policy": final_label_policy,
        "prompt_version": prompt_version,
        "ids": list(selected_ids),
    }
