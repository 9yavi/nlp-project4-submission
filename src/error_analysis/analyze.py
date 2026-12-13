"""Analyze direct and pivot translations with a small, reproducible Facts Graph.

The extractor is deliberately local and language-independent. It does not claim
complete named-entity coverage; it makes numeric, time, date and capitalization
facts explicit and exposes every value used in an aggregate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from src.translate import BEAMS, MAX_NEW_TOKENS, MODEL, PIVOT, SEED

ROOT = Path(__file__).resolve().parents[2]
MODEL_REVISION = "f8d333a098d19b4fd9a8b18f94170487ad3f821d"
FORWARD = "uzn_Latn → kaz_Cyrl"
REVERSE = "kaz_Cyrl → uzn_Latn"
DIRECTIONS = {
    FORWARD: ("uzn_Latn", "kaz_Cyrl"),
    REVERSE: ("kaz_Cyrl", "uzn_Latn"),
}
FIELDS = ("id", "source", "reference", "direct", "pivot_en", "pivot")

NUMBER_RE = re.compile(
    r"(?<![\w])(?:[-+]?(?:\d+(?:[.,]\d+)*|\d+[.,]\d+)|"
    r"\b(?:bir|ikki|uch|tort|to'rt|bes[h]?|olti|yetti|sakkiz|to'qqiz|o'n|"
    r"eki|екі|бір|бірі|үш|төрт|бес|алты|жеті|сегіз|тоғыз|он|"
    r"one|two|three|four|five|six|seven|eight|nine|ten)\b)",
    re.IGNORECASE,
)
TIME_RE = re.compile(
    r"(?<!\w)(?:\d{1,2}:\d{2}(?:\s*(?:a\.?m\.?|p\.?m\.?|AM|PM))?|"
    r"\b\d{1,2}(?:-\d{1,2})?\s*(?:da|дан|де|та|at|AM|PM)\b)",
    re.IGNORECASE,
)
TITLE_RE = re.compile(
    r"(?<!\w)(?:[A-ZА-ЯІӘӨҮҰҚҒҺЁ][\w'’-]*"
    r"(?:[\s-]+[A-ZА-ЯІӘӨҮҰҚҒҺЁ][\w'’-]*)*)",
)

NUMBER_WORDS = {
    "bir": "1", "one": "1", "ikki": "2", "two": "2", "uch": "3",
    "three": "3", "tort": "4", "to'rt": "4", "four": "4",
    "bes": "5", "besh": "5", "five": "5", "olti": "6", "six": "6",
    "yetti": "7", "seven": "7", "sakkiz": "8", "eight": "8",
    "to'qqiz": "9", "toqqiz": "9", "nine": "9",
    "o'n": "10", "on": "10", "ten": "10",
    "бір": "1", "бірі": "1", "eki": "2", "екі": "2", "үш": "3",
    "төрт": "4", "бес": "5", "алты": "6", "жеті": "7", "сегіз": "8",
    "тоғыз": "9", "он": "10",
}


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.casefold()
    text = re.sub(r"[\s]+", " ", text)
    text = re.sub(r"[^\w\s:.,/-]", "", text)
    return text.strip(" \t.,")


def normalize_fact_value(value: str) -> str:
    value = normalize_text(value)
    value = value.replace(" ", "")
    if value in NUMBER_WORDS:
        return NUMBER_WORDS[value]
    if re.fullmatch(r"\d+", value):
        return str(int(value))
    # A conservative Cyrillic-to-Latin approximation lets traceable Latin
    # and Cyrillic name spellings join the same fact node.
    transliteration = str.maketrans({
        "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e",
        "ё": "yo", "ж": "j", "з": "z", "и": "i", "й": "y", "к": "k",
        "л": "l", "м": "m", "н": "n", "о": "o", "п": "p", "р": "r",
        "с": "s", "т": "t", "у": "u", "ф": "f", "х": "h", "ц": "ts",
        "ч": "ch", "ш": "sh", "щ": "shch", "ъ": "", "ы": "y", "ь": "",
        "э": "e", "ю": "yu", "я": "ya", "қ": "q", "ғ": "g", "ү": "u",
        "ұ": "u", "ө": "o", "ә": "a", "һ": "h",
    })
    return value.translate(transliteration)


def extract_facts(text: str) -> list[dict[str, str]]:
    """Return de-duplicated fact nodes found in *text*."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    nodes: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()

    def add(category: str, value: str) -> None:
        normalized = normalize_fact_value(value)
        if not normalized:
            return
        key = (category, normalized)
        if key not in seen:
            seen.add(key)
            nodes.append({
                "id": f"{category}:{normalized}",
                "type": category,
                "value": value.strip(),
                "normalized": normalized,
            })

    for match in TIME_RE.finditer(text):
        add("time", match.group(0))
    for match in NUMBER_RE.finditer(text):
        add("number", match.group(0))
    for match in TITLE_RE.finditer(text):
        candidate = match.group(0).strip()
        if len(candidate) >= 2 and candidate.casefold() not in {"the", "a", "an"}:
            add("name", candidate)
    return nodes


def _fact_ids(text: str) -> set[str]:
    return {node["id"] for node in extract_facts(text)}


def build_facts_graph(record: Mapping[str, str]) -> dict:
    """Build a source- and route-centered Facts Graph for one translation record."""
    if not isinstance(record, Mapping):
        raise TypeError("record must be a mapping")
    for field in ("id", "source", "reference", "direct", "pivot"):
        if not isinstance(record.get(field), str):
            raise ValueError(f"missing or invalid {field}")

    texts = {
        "source": record["source"],
        "reference": record["reference"],
        "direct": record["direct"],
        "pivot_en": record.get("pivot_en", ""),
        "pivot": record["pivot"],
    }
    nodes = [
        {"id": f"role:{role}", "type": "text_role", "value": role}
        for role in texts
    ]
    node_ids = {node["id"] for node in nodes}
    edges = []
    for role, text in texts.items():
        for fact in extract_facts(text):
            if fact["id"] not in node_ids:
                nodes.append(fact)
                node_ids.add(fact["id"])
            edges.append({
                "subject": f"role:{role}",
                "predicate": "mentions",
                "object": fact["id"],
            })

    return {
        "id": str(record["id"]),
        "nodes": nodes,
        "edges": edges,
    }


def compare_facts_graphs(source_graph: Mapping, candidate_graph: Mapping) -> dict:
    """Compare explicit directed edges in manually annotated fact graphs."""
    for label, graph in (("source", source_graph), ("candidate", candidate_graph)):
        if not isinstance(graph, Mapping):
            raise TypeError(f"{label} graph must be a mapping")
        nodes = graph.get("nodes")
        edges = graph.get("edges")
        if not isinstance(nodes, list) or not isinstance(edges, list):
            raise ValueError(f"{label} graph requires nodes and edges lists")
        node_ids = {
            node.get("id") for node in nodes
            if isinstance(node, Mapping) and isinstance(node.get("id"), str)
        }
        if len(node_ids) != len(nodes):
            raise ValueError(f"{label} graph nodes must have unique string IDs")
        for edge in edges:
            if (
                not isinstance(edge, Mapping)
                or not isinstance(edge.get("subject"), str)
                or not isinstance(edge.get("predicate"), str)
                or not isinstance(edge.get("object"), str)
                or edge["subject"] not in node_ids
                or edge["object"] not in node_ids
            ):
                raise ValueError(f"{label} graph has an invalid directed edge")

    def edge_set(graph: Mapping) -> set[tuple[str, str, str]]:
        return {
            (edge["subject"], edge["predicate"], edge["object"])
            for edge in graph["edges"]
        }

    source_edges = edge_set(source_graph)
    candidate_edges = edge_set(candidate_graph)
    preserved = source_edges & candidate_edges
    additional = candidate_edges - source_edges
    return {
        "source_relations": len(source_edges),
        "candidate_relations": len(candidate_edges),
        "preserved_relations": len(preserved),
        "lost_relations": sorted(source_edges - candidate_edges),
        "additional_relations": sorted(additional),
        "preservation_rate": (
            round(len(preserved) / len(source_edges), 6) if source_edges else None
        ),
    }


def _preserved(source_text: str, candidate_text: str) -> dict:
    source_ids = _fact_ids(source_text)
    candidate_ids = _fact_ids(candidate_text)
    preserved = sorted(source_ids & candidate_ids)
    lost = sorted(source_ids - candidate_ids)
    return {
        "source_facts": len(source_ids),
        "candidate_facts": len(candidate_ids),
        "preserved_fact_ids": preserved,
        "lost_fact_ids": lost,
        "preservation_rate": (
            round(len(preserved) / len(source_ids), 6) if source_ids else None
        ),
    }


def analyze_record(record: Mapping[str, str], direction: str | None = None) -> dict:
    """Analyze one aligned paired-translations record."""
    graph = build_facts_graph(record)
    source = record["source"]
    direct = record["direct"]
    pivot_en = record.get("pivot_en", "")
    pivot = record["pivot"]
    reference = record["reference"]

    direct_result = _preserved(source, direct)
    pivot_result = _preserved(source, pivot)
    intermediate_result = _preserved(source, pivot_en)
    reference_result = _preserved(source, reference)

    direct_only_lost = sorted(set(direct_result["lost_fact_ids"]) - set(pivot_result["lost_fact_ids"]))
    pivot_only_lost = sorted(set(pivot_result["lost_fact_ids"]) - set(direct_result["lost_fact_ids"]))

    if not direct_result["lost_fact_ids"] and not pivot_result["lost_fact_ids"]:
        classification = "no_detected_fact_loss"
    elif len(direct_result["lost_fact_ids"]) > len(pivot_result["lost_fact_ids"]):
        classification = "pivot_preserved_more"
    elif len(pivot_result["lost_fact_ids"]) > len(direct_result["lost_fact_ids"]):
        classification = "direct_preserved_more"
    elif direct_only_lost or pivot_only_lost:
        classification = "different_fact_loss"
    else:
        classification = "matched_fact_loss"

    if not pivot_en.strip():
        intermediate_result["preservation_rate"] = None

    return {
        "id": str(record["id"]),
        "direction": direction,
        "source": source,
        "reference": reference,
        "direct": direct,
        "pivot_en": pivot_en,
        "pivot": pivot,
        "facts_graph": graph,
        "fact_preservation": {
            "direct": direct_result,
            "pivot": pivot_result,
            "english_intermediate": intermediate_result,
            "reference": reference_result,
        },
        "classification": classification,
        "direct_only_lost_fact_ids": direct_only_lost,
        "pivot_only_lost_fact_ids": pivot_only_lost,
    }


def read_records(path: Path) -> list[dict]:
    records = []
    seen = set()
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from exc
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            for field in FIELDS:
                if not isinstance(record.get(field), str):
                    raise ValueError(
                        f"{path}:{line_number}: {field} must be a string"
                    )
            for field in ("id", "source", "reference"):
                if not record[field].strip():
                    raise ValueError(
                        f"{path}:{line_number}: {field} must be nonempty"
                    )
            record_id = record["id"]
            if record_id in seen:
                raise ValueError(f"{path}:{line_number}: duplicate ID {record_id}")
            seen.add(record_id)
            records.append(record)
    if not records:
        raise ValueError(f"{path}: no translation records")
    return records


def validate_paired_directions(
    forward_records: Sequence[Mapping[str, str]],
    reverse_records: Sequence[Mapping[str, str]],
) -> None:
    """Verify reverse inputs are the exact source/reference swap in frozen order."""
    forward_ids = [record["id"] for record in forward_records]
    reverse_ids = [record["id"] for record in reverse_records]
    if forward_ids != reverse_ids:
        raise ValueError("forward and reverse IDs must match exactly in the same order")
    for forward, reverse in zip(forward_records, reverse_records):
        if reverse["source"] != forward["reference"]:
            raise ValueError(f"{forward['id']}: reverse source does not match forward reference")
        if reverse["reference"] != forward["source"]:
            raise ValueError(f"{forward['id']}: reverse reference does not match forward source")


def analyze_records(records: Sequence[Mapping[str, str]], direction: str | None = None) -> dict:
    """Aggregate route fact preservation and return representative cases."""
    analyses = [analyze_record(record, direction) for record in records]
    route_totals: dict[str, dict] = {}
    for route in ("direct", "pivot", "english_intermediate", "reference"):
        key = "english_intermediate" if route == "english_intermediate" else route
        source_facts = sum(
            item["fact_preservation"][key]["source_facts"] for item in analyses
        )
        preserved_facts = sum(
            len(item["fact_preservation"][key]["preserved_fact_ids"])
            for item in analyses
        )
        route_totals[route] = {
            "source_facts": source_facts,
            "preserved_facts": preserved_facts,
            "preservation_rate": (
                round(preserved_facts / source_facts, 6) if source_facts else None
            ),
        }

    loss_counts = Counter(item["classification"] for item in analyses)
    ranked = sorted(
        analyses,
        key=lambda item: (
            len(item["fact_preservation"]["direct"]["lost_fact_ids"])
            + len(item["fact_preservation"]["pivot"]["lost_fact_ids"]),
            len(item["fact_preservation"]["direct"]["lost_fact_ids"]),
            item["id"],
        ),
        reverse=True,
    )
    return {
        "direction": direction,
        "sentence_pairs": len(analyses),
        "fact_preservation": route_totals,
        "classifications": dict(sorted(loss_counts.items())),
        "representative_cases": ranked,
    }


def _write_jsonl(path: Path, rows: Iterable[Mapping]) -> None:
    absolute = _absolute_without_symlinks(path)
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(absolute, flags, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_text(path: Path, text: str) -> None:
    absolute = _absolute_without_symlinks(path)
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(absolute, flags, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        stream.write(text)


def _absolute_without_symlinks(path: Path) -> Path:
    absolute = Path(os.path.abspath(Path(path).expanduser()))
    current = Path(absolute.anchor)
    for part in absolute.parts[1:]:
        current = current / part
        if os.path.lexists(current) and current.is_symlink():
            raise ValueError(f"symlink paths are not allowed: {path}")
    return absolute


def _ensure_public_directory(path: Path) -> Path:
    absolute = _absolute_without_symlinks(path)
    try:
        absolute.relative_to(ROOT)
    except ValueError as exc:
        raise ValueError("public output directory must be inside the submission checkout") from exc
    absolute.mkdir(parents=True, exist_ok=True)
    if not absolute.is_dir():
        raise ValueError("public output path must be a directory")
    return absolute


def _ensure_private_directory(path: Path) -> Path:
    absolute = _absolute_without_symlinks(path)
    roots = [ROOT]
    team_repo = ROOT.parent / "nlp-project4-mt"
    if team_repo.exists():
        roots.append(team_repo.resolve())
    if any((ancestor / ".git").exists() for ancestor in (absolute, *absolute.parents)):
        raise ValueError(
            "private traces must be outside both repository checkouts and all Git checkouts"
        )
    for repo_root in roots:
        try:
            absolute.relative_to(repo_root)
        except ValueError:
            continue
        raise ValueError(
            "private traces must be outside both repository checkouts and all Git checkouts"
        )
    absolute.mkdir(parents=True, exist_ok=True)
    if not absolute.is_dir():
        raise ValueError("private trace path must be a directory")
    return absolute


def _validate_run_metadata(
    settings: Mapping,
    records: Sequence[Mapping[str, str]],
    direction: str,
    manifest_digest: str,
    input_digest: str,
    manifest: Mapping | None = None,
) -> None:
    source_lang, target_lang = DIRECTIONS[direction]
    expected = {
        "source_lang": source_lang,
        "target_lang": target_lang,
        "pivot_lang": PIVOT,
        "model": MODEL,
        "model_revision": MODEL_REVISION,
        "split": "devtest",
        "sentence_pairs": len(records),
        "frozen_manifest_sha256": manifest_digest,
        "seed": SEED,
        "num_beams": BEAMS,
        "max_new_tokens": MAX_NEW_TOKENS,
        "do_sample": False,
    }
    for field, value in expected.items():
        if settings.get(field) != value:
            raise ValueError(f"run settings mismatch for {field}")
    if settings.get("output_sha256") != input_digest:
        raise ValueError("run settings output SHA-256 does not match the translations")
    if settings.get("ids") is not None and settings.get("ids") != [
        row["id"] for row in records
    ]:
        raise ValueError("run settings IDs differ from translations or frozen order")
    if settings.get("direction") not in (None, "forward", "reverse"):
        raise ValueError("run settings have an unsupported direction")
    if settings.get("direction") is not None and settings["direction"] != (
        "forward" if direction == FORWARD else "reverse"
    ):
        raise ValueError("run settings direction does not match the requested direction")
    if manifest is not None:
        for field in ("dataset", "dataset_revision"):
            if not isinstance(manifest.get(field), str) or settings.get(field) != manifest[field]:
                raise ValueError(f"run settings mismatch for frozen {field}")


def _safe_summary(
    records: Sequence[Mapping[str, str]],
    direction: str,
    input_digest: str,
    manifest_digest: str | None,
    settings_digest: str | None,
    case_limit: int,
) -> tuple[dict, list[dict]]:
    analyzed = [analyze_record(record, direction) for record in records]
    route_names = ("direct", "english_intermediate", "pivot", "reference")
    routes = {}
    for route in route_names:
        source_facts = sum(
            item["fact_preservation"][route]["source_facts"] for item in analyzed
        )
        preserved = sum(
            len(item["fact_preservation"][route]["preserved_fact_ids"])
            for item in analyzed
        )
        observed_scripts = Counter(
            _script_category(
                record["pivot_en"] if route == "english_intermediate" else record[route]
            )
            for record in records
        )
        script_counts = {
            category: observed_scripts[category]
            for category in ("latin_only", "cyrillic_only", "mixed", "other", "empty")
        }
        routes[route] = {
            "detected_source_facts": source_facts,
            "preserved_detected_facts": preserved,
            "heuristic_overlap": (
                round(preserved / source_facts, 6) if source_facts else None
            ),
            "script_counts": script_counts,
        }
    classes = Counter(item["classification"] for item in analyzed)
    ranked = sorted(
        analyzed,
        key=lambda item: (
            len(item["fact_preservation"]["direct"]["lost_fact_ids"])
            + len(item["fact_preservation"]["pivot"]["lost_fact_ids"]),
            len(item["fact_preservation"]["direct"]["lost_fact_ids"]),
            item["id"],
        ),
        reverse=True,
    )
    safe_candidates = [
        {
            "id": item["id"],
            "classification": item["classification"],
            "detected_source_facts": item["fact_preservation"]["direct"]["source_facts"],
            "direct_preserved_facts": len(
                item["fact_preservation"]["direct"]["preserved_fact_ids"]
            ),
            "pivot_preserved_facts": len(
                item["fact_preservation"]["pivot"]["preserved_fact_ids"]
            ),
        }
        for item in ranked[:case_limit]
    ]
    summary = {
        "schema_version": 1,
        "extractor_version": 3,
        "evidence_status": "held_out" if manifest_digest else "fixture_or_development",
        "direction": direction,
        "sentence_pairs": len(records),
        "input_sha256": input_digest,
        "manifest_sha256": manifest_digest,
        "settings_sha256": settings_digest,
        "fact_preservation": routes,
        "classifications": dict(sorted(classes.items())),
        "method": {
            "facts": (
                "Normalized Arabic numerals, selected Uzbek/English/Kazakh number "
                "words, time expressions and title-cased spans."
            ),
            "preservation": "Exact normalized source/candidate fact-ID overlap.",
            "limitations": (
                "Heuristic overlap is not semantic fact accuracy. It misses relations, "
                "morphology and variant spellings; reference overlap is a diagnostic "
                "baseline, not a quality ceiling."
            ),
        },
        "candidate_selection": (
            "Top case_limit by combined direct+pivot detected fact-loss count, "
            "then direct loss count, then descending ID; selected IDs are for review only."
        ),
    }
    return summary, safe_candidates


def _script_category(text: str) -> str:
    if not text.strip():
        return "empty"
    has_latin = False
    has_cyrillic = False
    has_other = False
    for character in text:
        if not unicodedata.category(character).startswith("L"):
            continue
        name = unicodedata.name(character, "")
        has_latin |= "LATIN" in name
        has_cyrillic |= "CYRILLIC" in name
        has_other |= "LATIN" not in name and "CYRILLIC" not in name
    if has_latin and has_cyrillic:
        return "mixed"
    if has_latin:
        return "latin_only"
    if has_cyrillic:
        return "cyrillic_only"
    return "other"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("translations", type=Path)
    parser.add_argument("--direction", choices=tuple(DIRECTIONS), required=True)
    parser.add_argument("--case-limit", type=int, default=20)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results/04-errors",
        help="Safe aggregate output directory inside the submission checkout.",
    )
    parser.add_argument("--manifest", type=Path, help="Optional frozen manifest to validate IDs")
    parser.add_argument("--settings", type=Path, help="Run sidecar required with a manifest")
    parser.add_argument(
        "--paired-forward",
        type=Path,
        help="Required for reverse analysis to validate source/reference swaps.",
    )
    parser.add_argument(
        "--private-output-dir",
        type=Path,
        help="Optional explicit private directory outside both repositories for raw traces.",
    )
    args = parser.parse_args()
    if args.case_limit < 1:
        parser.error("--case-limit must be positive")

    try:
        translations_path = _absolute_without_symlinks(args.translations)
        if args.manifest:
            args.manifest = _absolute_without_symlinks(args.manifest)
        if args.settings:
            args.settings = _absolute_without_symlinks(args.settings)
        if args.paired_forward:
            args.paired_forward = _absolute_without_symlinks(args.paired_forward)
        if args.direction == REVERSE and args.paired_forward is None:
            raise ValueError("--paired-forward is required for reverse analysis")
        if args.direction == FORWARD and args.paired_forward is not None:
            raise ValueError("--paired-forward only applies to reverse analysis")
        records = read_records(translations_path)
        if args.paired_forward:
            validate_paired_directions(read_records(args.paired_forward), records)
        input_digest = hashlib.sha256(translations_path.read_bytes()).hexdigest()
        manifest_digest = None
        if args.manifest:
            manifest_raw = args.manifest.read_bytes()
            manifest = json.loads(manifest_raw.decode("utf-8"))
            if not isinstance(manifest, dict):
                raise ValueError("manifest must be a JSON object")
            expected_ids = manifest.get("ids")
            if (
                manifest.get("split") != "devtest"
                or not isinstance(expected_ids, list)
                or any(not isinstance(item, str) or not item for item in expected_ids)
                or len(set(expected_ids)) != len(expected_ids)
                or expected_ids != [row["id"] for row in records]
            ):
                raise ValueError("translation IDs differ from the frozen manifest or order")
            if not isinstance(manifest.get("dataset"), str) or not isinstance(
                manifest.get("dataset_revision"), str
            ):
                raise ValueError("frozen manifest must pin dataset and revision")
            manifest_digest = hashlib.sha256(manifest_raw).hexdigest()
            if args.settings is None:
                raise ValueError("--settings is required when validating a frozen manifest")
            settings_raw = args.settings.read_bytes()
            settings = json.loads(settings_raw.decode("utf-8"))
            if not isinstance(settings, dict):
                raise ValueError("run settings must be a JSON object")
            _validate_run_metadata(
                settings,
                records,
                args.direction,
                manifest_digest,
                input_digest,
                manifest,
            )
            settings_digest = hashlib.sha256(settings_raw).hexdigest()
        else:
            if args.settings:
                raise ValueError("--settings requires --manifest")
            settings_digest = None

        output_dir = _ensure_public_directory(args.output_dir)
        summary, candidates = _safe_summary(
            records,
            args.direction,
            input_digest,
            manifest_digest,
            settings_digest,
            args.case_limit,
        )
        _write_text(
            output_dir / "analysis.json",
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        )
        _write_jsonl(output_dir / "candidate-ids.jsonl", candidates)
        if args.private_output_dir:
            private_dir = _ensure_private_directory(args.private_output_dir)
            _write_jsonl(
                private_dir / "traces.jsonl",
                (
                    analyze_record(record, args.direction)
                    for record in records
                ),
            )
        print(f"Wrote safe M4 summary for {len(records)} records.")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
