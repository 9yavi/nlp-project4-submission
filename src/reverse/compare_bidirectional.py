"""Audit and compare saved separate and shared LoRA predictions without exporting text."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path

from src.dataset.expanded import file_hash
from src.dataset.prepare import MANIFEST, ROOT, align, read_jsonl, verify_manifest
from src.reverse.adaptation import (DIRECTION_TAGS, MATCHED_FORWARD_RUN, TRAIN_COUNT, VALIDATION_COUNT,
                                    directed_id_hash, load_splits, run_directions, verify_forward_split)
from src.reverse.audit import script_counts
from src.reverse.compare_adapter import paired_intervals, read_run
from src.reverse.run import MODEL_REVISION, MODEL_SHA256, require_committed_manifest, score
from src.translate import BEAMS, MAX_NEW_TOKENS, MODEL, SEED


def read_json(path):
    return json.loads(path.read_bytes())


def published_direct(path, prediction_hash, metadata):
    if file_hash(path) != prediction_hash:
        raise ValueError(f"{path.name} does not match its published prediction hash")
    rows = [{"id": row["id"], "source": row["source"], "reference": row["reference"],
             "translation": row["direct"]} for row in read_jsonl(path)]
    measured = score(rows, {"direct": "translation"})
    if any(metadata["routes"]["direct"][key] != value for key, value in measured["routes"]["direct"].items()):
        raise ValueError(f"{path.name} Direct scores differ from the published evidence")
    if measured["metric_signatures"] != metadata["metric_signatures"]:
        raise ValueError(f"{path.name} metric signatures differ")
    return rows, {**metadata, **measured, "output_sha256": prediction_hash}


def validate_training(directory, mode, ids, audit, forward):
    checkpoint = read_json(directory / "selected.json")["checkpoint"]
    evidence = read_json(directory / checkpoint / "task02-training.json")
    selection = evidence["checkpoint_selection"]
    directions = run_directions(mode)
    total = TRAIN_COUNT * len(directions)
    history_steps = [135, 270, 405, 540, 675] if mode == "reverse" else [270, 540, 810, 1080, 1349]
    expected = {
        "method": "lora", "training_direction": mode, "evidence_status": "genuine",
        "model_revision": MODEL_REVISION, "base_weights_sha256": MODEL_SHA256,
        "dataset_revision": audit["flores_revision"], "manifest_sha256": audit["manifest_sha256"],
        "manifest_commit": audit["manifest_commit"], "split_sha256": audit["split_sha256"],
        "examples_seen": total, "epochs": 1, "optimizer_steps": history_steps[-1],
        "last_update_examples": total % 20, "effective_batch_size": 20, "microbatch_size": 4,
        "ordered_directed_examples_sha256": directed_id_hash([(item, d) for item in ids for d in directions]),
    }
    for key in ("seed", "learning_rate", "lora_settings", "precision", "optimizer", "max_tokens"):
        expected[key] = forward[key]
    for key, value in expected.items():
        if evidence[key] != value:
            raise ValueError(f"{mode} training evidence differs in {key}")
    if any(evidence[key] != forward["frozen_parameter_sha256_before"]
           for key in ("frozen_parameter_sha256_before", "frozen_parameter_sha256_after")):
        raise ValueError(f"{mode} frozen parameters differ from the original base")
    if evidence["trainable"] != forward["trainable"]:
        raise ValueError(f"{mode} trainable parameters differ from PR #4 LoRA")
    coverage = evidence["direction_coverage"]
    if set(coverage) != set(directions) or set(selection["cold_reload_probe_by_direction_sha256"]) != set(directions):
        raise ValueError(f"{mode} is missing direction coverage or fresh reload evidence")
    for direction, (source, target) in ((d, DIRECTION_TAGS[d]) for d in directions):
        if coverage[direction] != {
            "source_lang": source, "target_lang": target, "train_examples": TRAIN_COUNT,
            "validation_examples": VALIDATION_COUNT,
            "ordered_alignment_ids_sha256": audit["split_sha256"]["train.opus-lines.txt"],
        }:
            raise ValueError(f"{mode} coverage disagrees for {direction}")
    history = selection["history"]
    if [item["step"] for item in history] != history_steps:
        raise ValueError(f"{mode} validation schedule differs from the task brief")
    for item in history:
        losses = item["direction_losses"]
        if set(losses) != set(directions) or sum(losses.values()) / len(losses) != item["loss"]:
            raise ValueError(f"{mode} validation loss must equally weight the included directions")
    best = min(history, key=lambda item: item["loss"])
    if (selection["step"], selection["loss"], checkpoint) != (best["step"], best["loss"], f"checkpoint-{best['step']}"):
        raise ValueError(f"{mode} did not select the lowest validation loss")
    return evidence


def build_report(args):
    _, _, split_ids, split = load_splits(args.splits)
    verify_forward_split(split)
    prior = read_json(MATCHED_FORWARD_RUN)
    forward_training = prior["training"]["lora"]
    frozen, alignment = align(args.data_dir, "devtest")
    manifest_hash = verify_manifest(MANIFEST, frozen, alignment, split["flores_revision"])
    manifest_commit = require_committed_manifest(MANIFEST)
    ids = [row[0] for row in frozen]
    root = args.runs_dir
    forward = read_json(ROOT / "results/01-forward/metrics.json")["held_out_full"]["nllb"]
    if args.published_forward:
        forward_base = published_direct(args.published_forward, forward["input_sha256"],
                                        {**forward["run_settings"], **forward})
        forward_source = "PR #2 verified paired file, Direct projection"
    else:
        forward_base = read_run(root / "adapter-forward-base.jsonl", ids, adapter=False)
        if forward_base[1]["output_sha256"] != prior["evaluation"]["output_sha256"]["baseline"]:
            raise ValueError("the local CUDA Direct baseline differs from PR #4")
        if any(forward["routes"]["direct"][key] != value
               for key, value in forward_base[1]["routes"]["direct"].items()):
            raise ValueError("the CUDA baseline does not reproduce the PR #2 aggregate scores")
        forward_source = "PR #4 verified CUDA Direct artifact; exact PR #2 paired file unavailable"
    reverse_baseline = read_json(ROOT / "results/02-reverse/metrics.json")["genuine_held_out"]["baseline"]
    reverse_file = root / "nllb-devtest-1012.jsonl"
    reverse_base = published_direct(reverse_file, reverse_baseline["output_sha256"],
                                    read_json(reverse_file.with_suffix(".settings.json")))
    forward_separate = read_run(root / "adaptation-comparison-lora.jsonl", ids, adapter=True)
    if forward_separate[1]["output_sha256"] != prior["evaluation"]["output_sha256"]["lora_13485"]:
        raise ValueError("the saved forward LoRA predictions differ from PR #4")
    reverse_separate = read_run(root / "bidirectional-reverse-separate.jsonl", ids, adapter=True)
    training = {"reverse": validate_training(args.reverse_training, "reverse", split_ids, split, forward_training)}
    runs = {"forward": {"direct": forward_base, "separate": forward_separate},
            "reverse": {"direct": reverse_base, "separate": reverse_separate}}
    if args.shared_training:
        training["shared"] = validate_training(args.shared_training, "shared", split_ids, split, forward_training)
        for direction in runs:
            runs[direction]["shared"] = read_run(root / f"bidirectional-{direction}-shared.jsonl", ids, adapter=True)
    result = {}
    for direction, systems in runs.items():
        expected = frozen if direction == "forward" else [(i, target, source) for i, source, target in frozen]
        signatures = systems["direct"][1]["metric_signatures"]
        source_tag, target_tag = DIRECTION_TAGS[direction]
        scores, provenance = {}, {}
        for name, (rows, settings) in systems.items():
            if [(row["id"], row["source"], row["reference"]) for row in rows] != expected:
                raise ValueError(f"{direction}/{name} is missing IDs or differs from the frozen source/reference order")
            controls = {
                "source_lang": source_tag, "target_lang": target_tag, "model": MODEL, "model_revision": MODEL_REVISION,
                "dataset_revision": split["flores_revision"], "frozen_manifest_sha256": manifest_hash,
                "split": "devtest", "sentence_pairs": len(ids), "seed": SEED, "num_beams": BEAMS,
                "max_new_tokens": MAX_NEW_TOKENS, "batch_size": 8, "do_sample": False, "precision": "float32",
                "metric_signatures": signatures,
            }
            historical_m1 = args.published_forward and direction == "forward" and name == "direct"
            if not historical_m1:
                controls.update({"device": "cuda", "torch_version": forward_training["torch_version"],
                                 "frozen_manifest_commit": manifest_commit,
                                 "dataset_fingerprints": alignment["sha256"], "direction": direction})
            if any(settings.get(key) != value for key, value in controls.items()):
                raise ValueError(f"{direction}/{name} decoding or dataset provenance differs")
            selected = (training["shared"] if name == "shared" else
                        (training["reverse"] if direction == "reverse" else forward_training)
                        if name == "separate" else None)
            if selected and settings.get("adaptation_checkpoint_sha256") != selected["checkpoint_selection"]["weights_sha256"]:
                raise ValueError(f"{direction}/{name} does not point to the selected checkpoint")
            scores[name] = {**settings["routes"]["direct"],
                            "output_scripts": script_counts(row["translation"] for row in rows)}
            provenance[name] = {field: settings.get(field) for field in
                                ("output_sha256", "adaptation_checkpoint_sha256", "device", "torch_version",
                                 "model_load_seconds", "generation_seconds")}
            provenance[name]["generation_scope"] = (
                "paired Direct and English pivot" if name == "direct" and (direction == "reverse" or historical_m1)
                else "Direct only")
            if historical_m1:
                provenance[name]["generation_seconds"] = settings["generation_seconds_this_session"]
        comparisons = {}
        pairs = [("direct", "separate")]
        if "shared" in systems:
            pairs += [("direct", "shared"), ("separate", "shared")]
        for baseline, adapted in pairs:
            comparisons[f"{adapted}_minus_{baseline}"] = {
                "deltas": {key: round(scores[adapted][key] - scores[baseline][key], 6) for key in ("bleu", "chrf")},
                "paired_intervals": paired_intervals(systems[baseline][0], systems[adapted][0], args.bootstrap),
            }
        result[direction] = {"sentence_pairs": len(ids), "language_tags": [source_tag, target_tag],
                             "forced_target_lang": target_tag,
                             "scores": scores, "provenance": provenance, "differences": comparisons}
    return {
        "evidence_status": "genuine", "stage": "complete" if args.shared_training else "separate_adapters",
        "preparation": split, "training": training, "evaluation": result, "forward_direct_source": forward_source,
        "decoding": {"seed": SEED, "num_beams": BEAMS, "max_new_tokens": MAX_NEW_TOKENS,
                     "batch_size": 8, "do_sample": False, "precision": "float32",
                     "new_run_device": "cuda", "dataset_fingerprints": alignment["sha256"]},
        "metric_signatures": reverse_base[1]["metric_signatures"],
        "software": {name: version(name) for name in ("torch", "transformers", "peft", "rapidfuzz", "sacrebleu")},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data-dir", "splits", "runs-dir", "reverse-training", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--shared-training", type=Path)
    parser.add_argument("--published-forward", type=Path)
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()
    try:
        if args.bootstrap <= 0:
            raise ValueError("use a positive number of bootstrap draws")
        report = build_report(args)
        with args.output.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps({direction: item["scores"] for direction, item in report["evaluation"].items()}, indent=2))
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
