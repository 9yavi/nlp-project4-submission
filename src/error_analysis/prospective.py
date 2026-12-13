"""Run and score the graph-first prospective NLLB fact-preservation experiment."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Mapping

from .analyze import DIRECTIONS, compare_facts_graphs

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_DIR = ROOT / "results/04-errors/prospective"
RUNS_DIR = EXPERIMENT_DIR / "runs"
ROUTES = ("direct", "pivot_en", "pivot")


def _read_json(path: Path) -> tuple[dict, str]:
    raw = path.read_bytes()
    value = json.loads(raw.decode("utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return value, hashlib.sha256(raw).hexdigest()


def _parse_aware_timestamp(value: str, label: str) -> datetime:
    if not isinstance(value, str):
        raise ValueError(f"{label} must be an ISO timestamp")
    try:
        timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{label} must be an ISO timestamp") from exc
    if timestamp.tzinfo is None:
        raise ValueError(f"{label} must include a timezone")
    return timestamp


def validate_examples(payload: Mapping) -> list[dict]:
    if not isinstance(payload, Mapping) or payload.get("schema_version") != 1:
        raise ValueError("unsupported prospective examples schema")
    if payload.get("graphs_locked_before_translation") is not True:
        raise ValueError("source graphs must be locked before translation")
    _parse_aware_timestamp(payload.get("graph_created_at"), "graph_created_at")
    examples = payload.get("examples")
    if not isinstance(examples, list) or not examples:
        raise ValueError("prospective examples must contain examples")
    ids = set()
    for example in examples:
        if not isinstance(example, Mapping):
            raise ValueError("each prospective example must be an object")
        identifier = example.get("id")
        direction = example.get("direction")
        if not isinstance(identifier, str) or not identifier or identifier in ids:
            raise ValueError("prospective example IDs must be unique nonempty strings")
        ids.add(identifier)
        if direction not in DIRECTIONS:
            raise ValueError(f"{identifier}: unsupported direction")
        if not isinstance(example.get("source"), str) or not example["source"].strip():
            raise ValueError(f"{identifier}: source must be a nonempty string")
        graph = example.get("source_graph")
        if not isinstance(graph, Mapping):
            raise ValueError(f"{identifier}: source_graph must be an object")
        compare_facts_graphs(graph, graph)
        if len(graph["nodes"]) < 2 or not graph["edges"]:
            raise ValueError(f"{identifier}: source_graph must define facts")
    if len(examples) != 2 or {
        example["direction"] for example in examples
    } != set(DIRECTIONS):
        raise ValueError("the prospective experiment requires one example per direction")
    return examples


def _edge_triples(edges: list[Mapping]) -> set[tuple[str, str, str]]:
    return {
        (edge["subject"], edge["predicate"], edge["object"])
        for edge in edges
    }


def score_graph(source_graph: Mapping, candidate_graph: Mapping) -> dict:
    comparison = compare_facts_graphs(source_graph, candidate_graph)
    source_edges = _edge_triples(source_graph["edges"])
    candidate_edges = _edge_triples(candidate_graph["edges"])
    reversals = sorted(
        (subject, predicate, object_, object_, predicate, subject)
        for subject, predicate, object_ in source_edges
        if subject != object_ and (object_, predicate, subject) in candidate_edges
    )
    return {
        "source_relations": comparison["source_relations"],
        "candidate_relations": comparison["candidate_relations"],
        "preserved_relations": comparison["preserved_relations"],
        "preservation_rate": comparison["preservation_rate"],
        "omitted_relations": comparison["lost_relations"],
        "additional_relations": comparison["additional_relations"],
        "role_reversals": [
            {
                "source": [subject, predicate, object_],
                "candidate": [reversed_subject, reversed_predicate, reversed_object],
            }
            for (
                subject,
                predicate,
                object_,
                reversed_subject,
                reversed_predicate,
                reversed_object,
            ) in reversals
        ],
    }


def verify_translation_run(
    examples_payload: Mapping, examples_sha256: str, translations_path: Path
) -> tuple[dict, list[dict], str]:
    raw = translations_path.read_bytes()
    output_sha256 = hashlib.sha256(raw).hexdigest()
    settings_path = translations_path.with_suffix(".settings.json")
    settings, _ = _read_json(settings_path)
    if settings.get("evidence_status") != "genuine_model_inference":
        raise ValueError("translation sidecar does not attest genuine model inference")
    if settings.get("output_sha256") != output_sha256:
        raise ValueError("translation JSONL does not match its output checksum")
    if settings.get("examples_sha256") != examples_sha256:
        raise ValueError("translation run used different graph-first examples")
    from src.reverse.run import BEAMS, MAX_NEW_TOKENS, MODEL, MODEL_REVISION, SEED

    expected_settings = {
        "model": MODEL,
        "model_revision": MODEL_REVISION,
        "seed": SEED,
        "num_beams": BEAMS,
        "max_new_tokens": MAX_NEW_TOKENS,
        "do_sample": False,
        "precision": "float32",
        "batch_size": 1,
    }
    if any(settings.get(key) != value for key, value in expected_settings.items()):
        raise ValueError("translation sidecar does not match the pinned NLLB settings")
    examples = validate_examples(examples_payload)
    started_at = _parse_aware_timestamp(settings.get("started_at"), "started_at")
    finished_at = _parse_aware_timestamp(settings.get("finished_at"), "finished_at")
    graph_created_at = _parse_aware_timestamp(
        examples_payload["graph_created_at"], "graph_created_at"
    )
    if started_at < graph_created_at or finished_at < started_at:
        raise ValueError("translation timestamps do not follow the locked source graphs")
    try:
        records = [
            json.loads(line)
            for line in raw.decode("utf-8").splitlines()
            if line.strip()
        ]
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("translation output must be valid UTF-8 JSONL") from exc
    if (
        len(records) != len(examples)
        or settings.get("example_count") != len(examples)
        or settings.get("ids") != [example["id"] for example in examples]
    ):
        raise ValueError("translation IDs or example count do not match the frozen examples")
    for record, example in zip(records, examples, strict=True):
        if not isinstance(record, Mapping):
            raise ValueError("each translation record must be a JSON object")
        if (
            record.get("id") != example["id"]
            or record.get("direction") != example["direction"]
            or record.get("source") != example["source"]
            or record.get("source_graph") != example["source_graph"]
            or not all(isinstance(record.get(route), str) for route in ROUTES)
        ):
            raise ValueError(f"{example['id']}: translation record is not aligned")
    if settings.get("directions") != sorted(
        {example["direction"] for example in examples}
    ):
        raise ValueError("translation sidecar directions do not match the examples")
    return settings, records, output_sha256


def evaluate_annotations(examples_payload: Mapping, annotations: Mapping) -> dict:
    examples = validate_examples(examples_payload)
    if not isinstance(annotations, Mapping) or annotations.get("schema_version") != 1:
        raise ValueError("unsupported annotation schema")
    if not isinstance(annotations.get("annotator"), str) or not annotations["annotator"].strip():
        raise ValueError("annotations require an annotator identifier")
    annotated_at = _parse_aware_timestamp(
        annotations.get("annotated_at"), "annotated_at"
    )
    graph_created_at = _parse_aware_timestamp(
        examples_payload["graph_created_at"], "graph_created_at"
    )
    if annotated_at < graph_created_at:
        raise ValueError("annotations cannot predate the locked source graphs")
    annotated_examples = annotations.get("examples")
    if not isinstance(annotated_examples, list) or any(
        not isinstance(item, Mapping) for item in annotated_examples
    ):
        raise ValueError("annotations must contain an examples array of objects")
    by_id = {item.get("id"): item for item in annotated_examples}
    expected_ids = {item["id"] for item in examples}
    if len(by_id) != len(expected_ids) or by_id.keys() != expected_ids:
        raise ValueError("annotation IDs must match prospective examples exactly")

    results = []
    for example in examples:
        annotation = by_id[example["id"]]
        route_graphs = annotation.get("route_graphs")
        if not isinstance(route_graphs, Mapping) or set(route_graphs) != set(ROUTES):
            raise ValueError(
                f"{example['id']}: annotations must cover {', '.join(ROUTES)}"
            )
        results.append(
            {
                "id": example["id"],
                "direction": example["direction"],
                "routes": {
                    route: score_graph(example["source_graph"], route_graphs[route])
                    for route in ROUTES
                },
            }
        )
    return {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "annotator": annotations["annotator"],
        "examples": results,
        "limitations": (
            "Exact directed-edge scoring measures consistency of explicit graph "
            "annotations, not translation quality. It is not language-aware; "
            "changed nodes and relation equivalences require human annotation."
        ),
    }


def translate_examples(examples: list[dict], translators: Mapping) -> list[dict]:
    from src.reverse.run import compare

    records = []
    for example in examples:
        source_lang, target_lang = DIRECTIONS[example["direction"]]
        translate = translators[example["direction"]]
        generated = next(
            compare(
                [(example["id"], example["source"], "")],
                translate,
                source_lang,
                target_lang,
            )
        )
        records.append(
            {
                "id": example["id"],
                "direction": example["direction"],
                "source": example["source"],
                "source_graph": example["source_graph"],
                "direct": generated["direct"],
                "pivot_en": generated["pivot_en"],
                "pivot": generated["pivot"],
            }
        )
    return records


def _write_evidence(output: Path, payload: dict, settings: dict | None = None) -> None:
    resolved = output.resolve()
    if not resolved.is_relative_to(RUNS_DIR.resolve()):
        raise ValueError(f"evidence output must be under {RUNS_DIR}")
    current = output.parent
    while current != ROOT and current != current.parent:
        if current.exists() and current.is_symlink():
            raise ValueError("symlinked evidence output path is not allowed")
        current = current.parent
    if output.exists() or output.is_symlink():
        raise ValueError(f"refusing to overwrite {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    data = (
        "".join(
            json.dumps(record, ensure_ascii=False) + "\n"
            for record in payload["records"]
        ).encode("utf-8")
        if "records" in payload
        else (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    )
    with output.open("xb") as stream:
        stream.write(data)
    if settings is not None:
        settings_path = output.with_suffix(".settings.json")
        settings["output_sha256"] = hashlib.sha256(data).hexdigest()
        try:
            with settings_path.open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(json.dumps(settings, ensure_ascii=False, indent=2) + "\n")
        except OSError:
            output.unlink(missing_ok=True)
            raise


def _load_runtime(model_dir: Path | None, device: str, direction: str):
    missing = [
        package
        for package in ("torch", "transformers")
        if importlib.util.find_spec(package) is None
    ]
    if missing:
        raise RuntimeError(
            "translation runtime unavailable; missing " + ", ".join(missing)
        )
    from src.reverse.run import MODEL_REVISION, load_translator

    model_load_started = perf_counter()
    translate, torch_version = load_translator(
        argparse.Namespace(
            model_dir=model_dir,
            model_revision=MODEL_REVISION,
            device=device,
            adapter=None,
            partial=None,
        ),
        *DIRECTIONS[direction],
    )
    model_load_seconds = perf_counter() - model_load_started
    return translate, torch_version, model_load_seconds, MODEL_REVISION


def _run_translations(
    examples: list[dict], model_dir: Path | None, device: str
) -> tuple[list[dict], str, float, float, str]:
    records_by_id = {}
    torch_versions = set()
    total_model_load_seconds = 0.0
    total_generation_seconds = 0.0
    model_revision = None
    for direction in dict.fromkeys(example["direction"] for example in examples):
        direction_examples = [
            example for example in examples if example["direction"] == direction
        ]
        translate, torch_version, load_seconds, model_revision = _load_runtime(
            model_dir, device, direction
        )
        torch_versions.add(torch_version)
        total_model_load_seconds += load_seconds
        generation_started = perf_counter()
        direction_records = translate_examples(direction_examples, {direction: translate})
        total_generation_seconds += perf_counter() - generation_started
        records_by_id.update({record["id"]: record for record in direction_records})
        del translate
    if len(torch_versions) != 1:
        raise RuntimeError("translation directions loaded different PyTorch versions")
    return (
        [records_by_id[example["id"]] for example in examples],
        next(iter(torch_versions)),
        total_model_load_seconds,
        total_generation_seconds,
        model_revision,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser("translate", help="run both pinned NLLB routes")
    run_parser.add_argument("--examples", type=Path, default=EXPERIMENT_DIR / "examples.json")
    run_parser.add_argument("--output", type=Path, required=True)
    run_parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    run_parser.add_argument("--model-dir", type=Path)
    score_parser = subparsers.add_parser(
        "score", help="score manually annotated output fact graphs"
    )
    score_parser.add_argument("--examples", type=Path, default=EXPERIMENT_DIR / "examples.json")
    score_parser.add_argument("--translations", type=Path, required=True)
    score_parser.add_argument("--annotations", type=Path, required=True)
    score_parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    try:
        examples_payload, examples_sha256 = _read_json(args.examples)
        examples = validate_examples(examples_payload)
        if args.command == "score":
            annotations, annotations_sha256 = _read_json(args.annotations)
            settings, _, translation_sha256 = verify_translation_run(
                examples_payload, examples_sha256, args.translations
            )
            annotated_at = _parse_aware_timestamp(
                annotations.get("annotated_at"), "annotated_at"
            )
            finished_at = _parse_aware_timestamp(
                settings["finished_at"], "finished_at"
            )
            if annotated_at < finished_at:
                raise ValueError("graph annotations must be created after inference")
            scores = evaluate_annotations(examples_payload, annotations)
            _write_evidence(
                args.output,
                {
                    **scores,
                    "examples_sha256": examples_sha256,
                    "annotations_sha256": annotations_sha256,
                    "translation_output_sha256": translation_sha256,
                    "model_revision": settings["model_revision"],
                },
            )
            return

        started_at = datetime.now(timezone.utc).isoformat()
        records, torch_version, model_load_seconds, generation_seconds, model_revision = (
            _run_translations(examples, args.model_dir, args.device)
        )
        from src.reverse.run import BEAMS, MAX_NEW_TOKENS, MODEL, MODEL_SHA256, SEED

        finished_at = datetime.now(timezone.utc).isoformat()
        output_data = {
            "records": records,
            "examples_sha256": examples_sha256,
        }
        settings = {
            "started_at": started_at,
            "finished_at": finished_at,
            "evidence_status": "genuine_model_inference",
            "model": MODEL,
            "model_revision": model_revision,
            "local_checkpoint_weights_sha256": MODEL_SHA256
            if args.model_dir
            else None,
            "seed": SEED,
            "num_beams": BEAMS,
            "max_new_tokens": MAX_NEW_TOKENS,
            "do_sample": False,
            "precision": "float32",
            "batch_size": 1,
            "torch_version": torch_version,
            "device": args.device,
            "model_load_seconds": round(model_load_seconds, 4),
            "generation_seconds": round(generation_seconds, 4),
            "examples_sha256": examples_sha256,
            "example_count": len(records),
            "ids": [record["id"] for record in records],
            "directions": sorted({record["direction"] for record in records}),
            "fact_graph_annotation_status": "pending_human_annotation",
        }
        _write_evidence(args.output, output_data, settings)
        print(f"Wrote {len(records)} genuine translation records to {args.output}")
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
