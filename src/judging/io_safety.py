"""Input validation, provenance hashing, and public/private storage guards for M3."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from src.translate import BEAMS, DATASET, MAX_NEW_TOKENS, MODEL, PIVOT, SEED

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = ROOT / "results" / "02-data" / "frozen-devtest.json"
PUBLIC_OUTPUT_ROOT = ROOT / "results" / "03-judging"

MODEL_REVISION = "f8d333a098d19b4fd9a8b18f94170487ad3f821d"
DATASET_REVISION = "286d1e920e5ad8cf3a5bbbb5baac111d13d082de"
COMMIT_SHA_RE = re.compile(r"[0-9a-f]{40}\Z")

FORWARD = "uzn_Latn → kaz_Cyrl"
REVERSE = "kaz_Cyrl → uzn_Latn"
DIRECTIONS: dict[str, tuple[str, str]] = {
    FORWARD: ("uzn_Latn", "kaz_Cyrl"),
    REVERSE: ("kaz_Cyrl", "uzn_Latn"),
}
DIRECTION_SLUGS: dict[str, str] = {
    FORWARD: "forward",
    REVERSE: "reverse",
}
REQUIRED_FIELDS = ("id", "source", "reference", "direct", "pivot_en", "pivot")

# Keys that must never appear inside public results/03-judging/ JSON artifacts.
FORBIDDEN_PUBLIC_KEYS = frozenset({
    "source",
    "reference",
    "pivot_en",
    "candidate_a",
    "candidate_b",
    "mapping",
    "mappings",
    "blind_key",
    "hidden_mapping",
    "hidden_mappings",
    "raw_response",
    "raw_api_response",
    "prompt",
    "user_prompt",
    "system_prompt",
    "api_key",
    "authorization",
})
# Route keys may hold numeric aggregate counts (e.g. {"direct": 12, "pivot": 8}),
# but must never hold string translation text in public outputs.
FORBIDDEN_STRING_PUBLIC_KEYS = frozenset({"direct", "pivot"})


def normalize_lf_bytes(raw: bytes) -> bytes:
    """Normalize CRLF line endings to LF for cross-platform SHA-256 parity."""
    return raw.replace(b"\r\n", b"\n")


def sha256_bytes(raw: bytes, *, normalize_lf: bool = False) -> str:
    data = normalize_lf_bytes(raw) if normalize_lf else raw
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, *, normalize_lf: bool = False) -> str:
    return sha256_bytes(path.read_bytes(), normalize_lf=normalize_lf)


def absolute_without_symlinks(path: Path) -> Path:
    """Return an absolute path while rejecting any symlinked path component."""
    absolute = Path(os.path.abspath(Path(path).expanduser()))
    current = Path(absolute.anchor)
    for part in absolute.parts[1:]:
        current = current / part
        if os.path.lexists(current) and current.is_symlink():
            raise ValueError(f"symlink paths are not allowed: {path}")
    return absolute


def ensure_public_directory(
    path: Path,
    *,
    allowed_root: Path | None = None,
) -> Path:
    """Ensure public aggregate outputs stay strictly inside results/03-judging/."""
    root = absolute_without_symlinks(allowed_root or PUBLIC_OUTPUT_ROOT)
    absolute = absolute_without_symlinks(path)
    try:
        absolute.relative_to(root)
    except ValueError as exc:
        raise ValueError(
            f"public output directory must stay inside {root}: {path}"
        ) from exc
    absolute.mkdir(parents=True, exist_ok=True)
    if not absolute.is_dir():
        raise ValueError(f"public output path must be a directory: {path}")
    return absolute


def ensure_private_directory(path: Path) -> Path:
    """Ensure private artifacts stay strictly outside all Git repositories."""
    absolute = absolute_without_symlinks(path)
    blocked_roots = [absolute_without_symlinks(ROOT)]
    sibling_team_repo = ROOT.parent / "nlp-project4-mt"
    if sibling_team_repo.exists():
        blocked_roots.append(absolute_without_symlinks(sibling_team_repo))

    for repo_root in blocked_roots:
        try:
            absolute.relative_to(repo_root)
        except ValueError:
            continue
        raise ValueError(
            "private judging outputs must be outside the repository checkout"
        )

    for ancestor in (absolute, *absolute.parents):
        if (ancestor / ".git").exists():
            raise ValueError(
                "private judging outputs must be outside any Git repository"
            )

    absolute.mkdir(parents=True, exist_ok=True)
    if not absolute.is_dir():
        raise ValueError(f"private output path must be a directory: {path}")
    return absolute


def assert_no_private_leak(
    payload: Any,
    *,
    forbidden_keys: frozenset[str] = FORBIDDEN_PUBLIC_KEYS,
    _path: str = "$",
) -> None:
    """Recursively reject forbidden private/text/mapping keys in public outputs."""
    if isinstance(payload, Mapping):
        for key, value in payload.items():
            key_str = str(key)
            key_lower = key_str.lower()
            if key_str in forbidden_keys or key_lower in forbidden_keys:
                raise ValueError(
                    f"refusing to write forbidden private key {key_str!r} to public output at {_path}"
                )
            if key_lower in FORBIDDEN_STRING_PUBLIC_KEYS and isinstance(value, str):
                raise ValueError(
                    f"refusing to write forbidden private key {key_str!r} text to public output at {_path}"
                )
            assert_no_private_leak(
                value,
                forbidden_keys=forbidden_keys,
                _path=f"{_path}.{key_str}",
            )
    elif isinstance(payload, (list, tuple)):
        for index, item in enumerate(payload):
            assert_no_private_leak(
                item,
                forbidden_keys=forbidden_keys,
                _path=f"{_path}[{index}]",
            )


def write_text_safe(path: Path, text: str, *, private: bool = False) -> Path:
    """Atomically write UTF-8 LF text via temp file while rejecting symlink targets."""
    absolute = absolute_without_symlinks(path)
    absolute.parent.mkdir(parents=True, exist_ok=True)
    if os.path.lexists(absolute) and absolute.is_symlink():
        raise ValueError(f"symlink output file is not allowed: {path}")

    tmp_path = absolute.with_name(f".{absolute.name}.{os.getpid()}.tmp")
    if os.path.lexists(tmp_path) and tmp_path.is_symlink():
        raise ValueError(f"symlink temporary file is not allowed: {tmp_path}")

    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    mode = 0o600 if private else 0o644
    try:
        descriptor = os.open(tmp_path, flags, mode)
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
        os.replace(tmp_path, absolute)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    return absolute


def write_json_safe(
    path: Path,
    payload: Mapping[str, Any],
    *,
    private: bool = False,
) -> Path:
    if not private:
        assert_no_private_leak(payload)
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    return write_text_safe(path, text, private=private)


def write_jsonl_safe(
    path: Path,
    rows: Iterable[Mapping[str, Any]],
    *,
    private: bool = False,
) -> Path:
    lines: list[str] = []
    for row in rows:
        if not private:
            assert_no_private_leak(row)
        lines.append(json.dumps(row, ensure_ascii=False))
    text = ("\n".join(lines) + "\n") if lines else ""
    return write_text_safe(path, text, private=private)


def load_frozen_manifest(path: Path = DEFAULT_MANIFEST) -> tuple[dict[str, Any], str]:
    """Load and validate the frozen FLORES+ devtest manifest and its LF SHA-256."""
    manifest_path = absolute_without_symlinks(path)
    raw = manifest_path.read_bytes()
    manifest = json.loads(raw.decode("utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError(f"{path}: frozen manifest must be a JSON object")
    if manifest.get("dataset") != DATASET or manifest.get("split") != "devtest":
        raise ValueError(f"{path}: manifest must describe {DATASET} devtest")
    revision = manifest.get("dataset_revision")
    if not isinstance(revision, str) or COMMIT_SHA_RE.fullmatch(revision) is None:
        raise ValueError(f"{path}: dataset_revision must be a 40-char commit SHA")
    ids = manifest.get("ids")
    if (
        not isinstance(ids, list)
        or not ids
        or any(not isinstance(item, str) or not item.strip() for item in ids)
    ):
        raise ValueError(f"{path}: ids must be a nonempty list of strings")
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate IDs in frozen manifest")
    return manifest, sha256_bytes(raw, normalize_lf=True)


def read_translation_records(path: Path) -> tuple[list[dict[str, str]], str]:
    """Read and validate paired Direct/Pivot translation records without dropping empties."""
    records_path = absolute_without_symlinks(path)
    digest = hashlib.sha256()
    records: list[dict[str, str]] = []
    seen_ids: set[str] = set()

    with records_path.open("rb") as stream:
        for line_number, raw_line in enumerate(stream, 1):
            digest.update(raw_line)
            if not raw_line.strip():
                continue
            location = f"{records_path}:{line_number}"
            try:
                row = json.loads(raw_line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(f"{location}: invalid UTF-8 JSON") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{location}: expected a JSON object")
            for field in REQUIRED_FIELDS:
                if not isinstance(row.get(field), str):
                    raise ValueError(f"{location}: {field} must be a string")
            for field in ("id", "source", "reference"):
                if not row[field].strip():
                    raise ValueError(f"{location}: {field} must be nonempty")
            row_id = row["id"]
            if row_id in seen_ids:
                raise ValueError(f"{location}: duplicate ID {row_id!r}")
            seen_ids.add(row_id)
            records.append({field: row[field] for field in REQUIRED_FIELDS})

    if not records:
        raise ValueError(f"{records_path}: no translation records found")
    return records, digest.hexdigest()


def validate_against_manifest(
    records: Sequence[Mapping[str, str]],
    manifest: Mapping[str, Any],
    manifest_sha256: str,
    settings: Mapping[str, Any],
    direction: str,
    input_sha256: str,
) -> None:
    """Verify held-out translation records and settings against the frozen manifest."""
    if direction not in DIRECTIONS:
        raise ValueError(f"unsupported direction {direction!r}")
    if not isinstance(settings, Mapping):
        raise ValueError("run settings must be a JSON object")

    expected_ids = manifest.get("ids")
    actual_ids = [row["id"] for row in records]
    if expected_ids != actual_ids:
        raise ValueError("translation IDs differ from frozen manifest IDs or order")

    source_lang, target_lang = DIRECTIONS[direction]
    expected_settings = {
        "source_lang": source_lang,
        "target_lang": target_lang,
        "pivot_lang": PIVOT,
        "dataset": manifest.get("dataset"),
        "dataset_revision": manifest.get("dataset_revision"),
        "model": MODEL,
        "model_revision": MODEL_REVISION,
        "split": "devtest",
        "sentence_pairs": len(records),
        "frozen_manifest_sha256": manifest_sha256,
        "seed": SEED,
        "num_beams": BEAMS,
        "max_new_tokens": MAX_NEW_TOKENS,
        "do_sample": False,
    }
    for key, expected_value in expected_settings.items():
        if settings.get(key) != expected_value:
            raise ValueError(
                f"run settings mismatch for {key}: expected {expected_value!r}, got {settings.get(key)!r}"
            )

    recorded_output_sha = settings.get("output_sha256")
    if recorded_output_sha is not None and recorded_output_sha != input_sha256:
        raise ValueError("run settings output_sha256 does not match translation JSONL")

    recorded_ids = settings.get("ids")
    if recorded_ids is not None and recorded_ids != actual_ids:
        raise ValueError("run settings ids differ from translation records")

    recorded_direction = settings.get("direction")
    expected_slug = DIRECTION_SLUGS[direction]
    if recorded_direction is not None and recorded_direction != expected_slug:
        raise ValueError(
            f"run settings direction {recorded_direction!r} does not match {expected_slug!r}"
        )


def validate_paired_directions(
    forward_records: Sequence[Mapping[str, str]],
    reverse_records: Sequence[Mapping[str, str]],
) -> None:
    """Verify reverse records have identical IDs and exact source/reference swap."""
    forward_ids = [row["id"] for row in forward_records]
    reverse_ids = [row["id"] for row in reverse_records]
    if forward_ids != reverse_ids:
        raise ValueError("forward and reverse IDs must match in exact frozen order")
    for forward, reverse in zip(forward_records, reverse_records, strict=True):
        if reverse["source"] != forward["reference"]:
            raise ValueError(
                f"ID {forward['id']}: reverse source does not match forward reference"
            )
        if reverse["reference"] != forward["source"]:
            raise ValueError(
                f"ID {forward['id']}: reverse reference does not match forward source"
            )
