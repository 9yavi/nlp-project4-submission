"""Re-score all ten complete cells and compare with the original paired baselines."""

import argparse
import json
import unicodedata
from importlib.metadata import version
from pathlib import Path

from src.dataset.expanded import file_hash
from src.dataset.prepare import MANIFEST, align, read_jsonl
from src.reverse.compare_adapter import paired_intervals
from src.reverse.full_matrix import (CHECKPOINTS, DIRECTIONS, FLORES, PINNED_WEIGHT_SHA256, REVERSE_SHA,
                                     digest, load_batches, validate_records)
from src.reverse.run import score
from src.translate import BEAMS, MAX_NEW_TOKENS, SEED

FORWARD_SHA = "c74bd4239ba08462ce9e56a5b14278b6f29ee35ed8019f08a9601a3f7a775e48"
PUBLISHED = {
    "forward": {"direct": (13.870266, 48.331987), "pivot": (13.368953, 46.793870)},
    "reverse": {"direct": (11.614880, 48.444286), "pivot": (10.861737, 47.155506)},
}


def classify(text):
    if not text.strip():
        return "empty"
    scripts = {unicodedata.name(char, "OTHER").split()[0] for char in text
               if unicodedata.category(char) in {"Lu", "Ll", "Lt", "Lo"}}
    return {frozenset({"LATIN"}): "latin_only", frozenset({"CYRILLIC"}): "cyrillic_only",
            frozenset({"LATIN", "CYRILLIC"}): "mixed"}.get(frozenset(scripts), "other")


def script_totals(texts):
    counts = dict.fromkeys(("latin_only", "cyrillic_only", "mixed", "other", "empty"), 0)
    for text in texts:
        counts[classify(text)] += 1
    return counts


def baseline_data(path, sha, ids, expected):
    if file_hash(path) != sha:
        raise ValueError(f"{path.name} does not match the published baseline digest")
    records = list(read_jsonl(path))
    if [row["id"] for row in records] != ids:
        raise ValueError(f"{path.name} has mismatched frozen IDs")
    for route, pair in expected.items():
        actual = score(records, {route: route})["routes"][route]
        if (actual["bleu"], actual["chrf"]) != pair:
            raise ValueError(f"{path.name} {route} score did not reproduce the published aggregate")
    return records


def read_cell(path, pairs, family, direction, route, split="devtest"):
    settings = json.loads(path.with_suffix(".settings.json").read_bytes())
    baseline_keys = {
        "system": family, "direction": direction, "route": route,
        "source_lang": DIRECTIONS[direction][0], "target_lang": DIRECTIONS[direction][1],
        "dataset_revision": FLORES, "manifest_sha256": file_hash(MANIFEST),
        "split": split, "seed": SEED, "do_sample": False,
        "input_sha256": digest(pairs), "source_baseline_sha256": REVERSE_SHA,
        "num_beams": 1 if family == "hymt3" else BEAMS, "max_new_tokens": MAX_NEW_TOKENS,
        "dtype": "bfloat16" if family == "hymt3" else "float32",
    }
    if any(settings.get(key) != value for key, value in baseline_keys.items()):
        raise ValueError(f"{direction}/{path.stem} metadata differs from the full protocol")
    if {name: info["revision"] for name, info in settings["models"].items()} != {
        repo: rev for repo, rev, _, _ in CHECKPOINTS[family]
    }:
        raise ValueError(f"{direction}/{path.stem} model pins differ")
    if any(info["weights_sha256"] != PINNED_WEIGHT_SHA256[name] for name, info in settings["models"].items()):
        raise ValueError(f"{direction}/{path.stem} weight hashes differ from their pinned snapshots")
    configuration = {key: value for key, value in settings.items() if key not in {
        "configuration_sha256", "output_sha256", "model_load_seconds_this_session", "rows",
        "generation_seconds", "peak_allocated_bytes", "peak_reserved_bytes", "batch_evidence",
    }}
    if digest(configuration) != settings["configuration_sha256"]:
        raise ValueError(f"{direction}/{path.stem} configuration digest differs")
    records = list(read_jsonl(path))
    pivot = route == "pivot"
    validate_records(records, pairs, pivot)
    journal, intervals = load_batches(path.with_suffix(".batches"), pairs, pivot, settings["configuration_sha256"])
    if records != journal or settings["batch_evidence"] != intervals or file_hash(path) != settings["output_sha256"]:
        raise ValueError(f"{direction}/{path.stem} predictions differ from verified batch journal")
    return records, settings


def report(runs, forward, reverse, data_dir):
    if version("sacrebleu") != "2.6.0":
        raise ValueError("expected SacreBLEU 2.6.0")
    ids = json.loads(MANIFEST.read_bytes())["ids"]
    if len(ids) != 1012 or len(set(ids)) != len(ids):
        raise ValueError("expected the 1,012 unique frozen IDs")
    bases = {"forward": baseline_data(forward, FORWARD_SHA, ids, PUBLISHED["forward"]),
             "reverse": baseline_data(reverse, REVERSE_SHA, ids, PUBLISHED["reverse"])}
    pairs = {d: [(row["id"], row["source"], row["reference"]) for row in rows] for d, rows in bases.items()}
    if pairs["forward"] != [(key, target, source) for key, source, target in pairs["reverse"]]:
        raise ValueError("the two published baselines disagree on benchmark pairs")
    dev, _ = align(data_dir, "dev")
    dev = dev[:10]
    dev_pairs = {"forward": dev, "reverse": [(key, target, source) for key, source, target in dev]}
    cells, development = {}, {}
    final_count = english_count = 0
    provenance = {}
    for direction, original in bases.items():
        for family in CHECKPOINTS:
            for route in (("pivot",) if family == "opus" else ("direct", "pivot")):
                stem = f"{family}-{route}"
                path = runs / direction / f"{stem}.jsonl"
                predictions, settings = read_cell(path, pairs[direction], family, direction, route)
                sample, sample_settings = read_cell(
                    runs.with_name("full-matrix-dev") / direction / f"{stem}.jsonl",
                    dev_pairs[direction], family, direction, route, "dev")
                if family in provenance and settings["models"] != provenance[family]:
                    raise ValueError(f"{family} used different local model files")
                provenance[family] = settings["models"]
                baseline = [{**row, "translation": row[route]} for row in original]
                measured = score(predictions, {route: "translation"})
                scores = measured["routes"][route]
                direct = PUBLISHED[direction][route]
                scripts = {"translation": script_totals(row["translation"] for row in predictions)}
                if route == "pivot":
                    english_count += len(predictions)
                    scripts["pivot_en"] = script_totals(row["pivot_en"] for row in predictions)
                final_count += len(predictions)
                batches = settings.pop("batch_evidence")
                cells[f"{direction}/{stem}"] = {
                    "settings": settings, "scores": scores, "metric_signatures": measured["metric_signatures"],
                    "nllb": dict(zip(("bleu", "chrf"), direct, strict=True)),
                    "delta": {name: round(scores[name] - old, 6)
                              for name, old in zip(("bleu", "chrf"), direct, strict=True)},
                    "paired_intervals": paired_intervals(baseline, predictions, 2000),
                    "script_counts": scripts, "batch_count": len(batches),
                    "dates_utc": [batches[0]["completed_at"], batches[-1]["completed_at"]],
                    "actual_batch_sizes": sorted({batch["batch_size"] for batch in batches}),
                    "execution_adjustments": [{"row_offset": batch["start"], **batch["execution_adjustment"]}
                                              for batch in batches if "execution_adjustment" in batch],
                    "batch_retries": [{"row_offset": batch["start"], **retry}
                                      for batch in batches for retry in batch["retries"]],
                }
                development[f"{direction}/{stem}"] = {
                    "rows": len(sample), "output_sha256": sample_settings["output_sha256"],
                    "script_counts": script_totals(row["translation"] for row in sample),
                    "scores": score(sample, {route: "translation"})["routes"][route],
                }
                if family == "hymt3" and direction == "reverse":
                    groups = {}
                    for label in scripts["translation"]:
                        subset = [row for row in predictions if classify(row["translation"]) == label]
                        if subset:
                            groups[label] = {"count": len(subset), **score(subset, {route: "translation"})["routes"][route]}
                    cells[f"{direction}/{stem}"]["descriptive_scores_by_output_script"] = groups
    if (final_count, english_count, len(cells)) != (10120, 6072, 10):
        raise ValueError("full matrix coverage incomplete")
    return {"evidence_status": "genuine", "unique_frozen_pairs": len(ids), "final_predictions": final_count,
            "english_intermediates": english_count, "dataset_revision": FLORES,
            "frozen_manifest_sha256": file_hash(MANIFEST),
            "baseline_prediction_sha256": {"forward": FORWARD_SHA, "reverse": REVERSE_SHA},
            "development": development, "cells": cells}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs/full-matrix"))
    parser.add_argument("--data-dir", type=Path, default=Path(".."))
    parser.add_argument("--forward-baseline", type=Path, required=True)
    parser.add_argument("--reverse-baseline", type=Path, default=Path("runs/reverse/nllb-devtest-1012.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = report(args.runs, args.forward_baseline, args.reverse_baseline, args.data_dir)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({key: cell["scores"] for key, cell in result["cells"].items()}, indent=2))


if __name__ == "__main__":
    main()
