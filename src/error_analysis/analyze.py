"""Analyze direct and pivot translations with a small, reproducible Facts Graph.

The extractor is deliberately local and language-independent. It does not claim
complete named-entity coverage; it makes numeric, time, date and capitalization
facts explicit and exposes every value used in an aggregate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Iterable, Iterator, Mapping, Sequence


NUMBER_RE = re.compile(
    r"(?<![\w])(?:[-+]?(?:\d+(?:[.,]\d+)*|\d+[.,]\d+)|"
    r"\b(?:bir|ikki|uch|tort|to'rt|bes[h]?|olti|yetti|sakkiz|to'qqiz|o'n|one|two|three|four|five|six|seven|eight|nine|ten)\b)"
,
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
    "to'qqiz": "9", "nine": "9", "o'n": "10", "ten": "10",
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
    value = value.translate(transliteration)
    return value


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
    nodes = []
    node_ids: set[str] = set()
    edges = []
    for role, text in texts.items():
        for fact in extract_facts(text):
            if fact["id"] not in node_ids:
                nodes.append(fact)
                node_ids.add(fact["id"])
            edges.append({
                "subject": role,
                "predicate": "mentions",
                "object": fact["id"],
            })

    return {
        "id": str(record["id"]),
        "nodes": nodes,
        "edges": edges,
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
            record_id = record.get("id")
            if not isinstance(record_id, str) or not record_id.strip():
                raise ValueError(f"{path}:{line_number}: id must be a nonempty string")
            if record_id in seen:
                raise ValueError(f"{path}:{line_number}: duplicate ID {record_id}")
            seen.add(record_id)
            if not isinstance(record.get("pivot"), str):
                raise ValueError(f"{path}:{line_number}: pivot must be a string")
            if not isinstance(record.get("direct"), str):
                raise ValueError(f"{path}:{line_number}: direct must be a string")
            records.append(record)
    if not records:
        raise ValueError(f"{path}: no translation records")
    return records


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
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("translations", type=Path)
    parser.add_argument("--direction", help="Human-readable route direction")
    parser.add_argument("--case-limit", type=int, default=20)
    parser.add_argument("--output-dir", type=Path, default=Path("results/04-errors"))
    parser.add_argument("--manifest", type=Path, help="Optional frozen manifest to validate IDs")
    args = parser.parse_args()
    if args.case_limit < 1:
        parser.error("--case-limit must be positive")

    try:
        records = read_records(args.translations)
        if args.manifest:
            manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
            if not isinstance(manifest, dict):
                raise ValueError("manifest must be a JSON object")
            if manifest.get("ids") != [row["id"] for row in records]:
                raise ValueError("translation IDs differ from the frozen manifest or order")

        result = analyze_records(records, args.direction)
        result["source_sha256"] = hashlib.sha256(args.translations.read_bytes()).hexdigest()
        result["method"] = {
            "facts": "De-duplicated normalized numbers, time expressions and title-cased names.",
            "preservation": "Exact normalized fact-ID overlap between source and candidate.",
            "limitations": "Coverage is heuristic, not complete semantic fact extraction.",
        }
        result["representative_cases"] = result["representative_cases"][:args.case_limit]

        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "analysis.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        _write_jsonl(
            args.output_dir / "cases.jsonl",
            result["representative_cases"],
        )
        handoff = {
            "purpose": "M4 route trace and fact-preservation handoff",
            "owner": "M4",
            "direction": args.direction,
            "source_records": str(args.translations),
            "source_sha256": result["source_sha256"],
            "manifest": str(args.manifest) if args.manifest else None,
            "analysis": str(args.output_dir / "analysis.json"),
            "cases": str(args.output_dir / "cases.jsonl"),
            "requirements": [
                "Preserve stable IDs and source/candidate/reference text.",
                "Do not replace fact-loss counts with automatic model-quality claims.",
                "Review representative cases with bilingual annotators.",
            ],
        }
        (args.output_dir / "cross-group-handoff.json").write_text(
            json.dumps(handoff, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(
            f"Wrote {len(records)} analyzed records to "
            f"{args.output_dir / 'analysis.json'}"
        )
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
