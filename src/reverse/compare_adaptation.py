"""Verify matched saved adaptation runs and write aggregate-only comparison evidence."""

import argparse
import json
import math
import sys
from importlib.metadata import version
from pathlib import Path

from src.dataset.expanded import file_hash
from src.dataset.prepare import KAZAKH, MANIFEST, UZBEK
from src.reverse.adaptation import EFFECTIVE_BATCH, PRIOR_RUN, TRAIN_COUNT, load_splits
from src.reverse.compare_adapter import MATCHED_SETTINGS, paired_intervals, read_run
from src.reverse.expanded import verify_pairs
from src.reverse.run import MODEL_REVISION, require_committed_manifest


def selected_training(directory, method, settings, audit):
    choice = json.loads((directory / "selected.json").read_bytes())["checkpoint"]
    result = json.loads((directory / choice / "task02-training.json").read_bytes())
    selection = result["checkpoint_selection"]
    validations = selection["history"]
    planned_steps = math.ceil(TRAIN_COUNT / EFFECTIVE_BATCH)
    if [item["step"] for item in validations] != list(range(135, planned_steps + 1, 135)):
        raise ValueError(f"{method} validation history is missing a planned checkpoint")
    expected_best = min(validations, key=lambda item: item["loss"])
    if choice != f"checkpoint-{expected_best['step']}" or (selection["step"], selection["loss"]) != (
        expected_best["step"], expected_best["loss"]
    ):
        raise ValueError(f"{method} checkpoint selection differs from the validation history")
    if any(result[key] != value for key, value in (
        ("evidence_status", "genuine"), ("method", method), ("model_revision", MODEL_REVISION),
        ("optimizer_steps", planned_steps), ("examples_seen", TRAIN_COUNT), ("epochs", 1),
        ("ordered_examples_sha256", audit["split_sha256"]["train.opus-lines.txt"]),
        ("last_update_examples", TRAIN_COUNT % EFFECTIVE_BATCH or EFFECTIVE_BATCH),
        ("effective_batch_size", EFFECTIVE_BATCH), ("split_sha256", audit["split_sha256"]),
        ("manifest_sha256", audit["manifest_sha256"]),
    )):
        raise ValueError(f"{method} training evidence differs from the matched experiment protocol")
    if result["frozen_parameter_sha256_before"] != result["frozen_parameter_sha256_after"]:
        raise ValueError(f"{method} frozen weights did not remain identical")
    if settings.get("adaptation_method") != method or settings.get("adaptation_checkpoint_sha256") != selection[
        "weights_sha256"
    ]:
        raise ValueError(f"{method} predictions could not be linked to the selected checkpoint")
    return result


def comparison(args):
    _, _, _, audit = load_splits(args.splits)
    manifest = json.loads(MANIFEST.read_bytes())
    ids = manifest["ids"]
    paths = {"baseline": args.baseline, "lora_5000": args.previous_lora,
             "lora_13485": args.lora, "partial_13485": args.partial}
    runs = {name: read_run(path, ids, adapter=name.startswith("lora")) for name, path in paths.items()}
    baseline, matched = runs["baseline"]
    published = json.loads(PRIOR_RUN.read_bytes())["evaluation"]["output_sha256"]
    if matched["output_sha256"] != published["baseline"] or runs["lora_5000"][1]["output_sha256"] != published["lora"]:
        raise ValueError("baseline and 5,000-pair predictions must match the previously published hashes")
    expected = (UZBEK, KAZAKH, "forward", "devtest", "direct", manifest["dataset_revision"],
                file_hash(MANIFEST), require_committed_manifest(MANIFEST), MODEL_REVISION)
    protocol = ("source_lang", "target_lang", "direction", "split", "route", "dataset_revision",
                "frozen_manifest_sha256", "frozen_manifest_commit", "model_revision")
    if tuple(matched[key] for key in protocol) != expected:
        raise ValueError("saved baseline differs from the frozen forward Direct experiment")
    if matched.get("adaptation_method"):
        raise ValueError("saved baseline is adapted")
    shared_keys = (*MATCHED_SETTINGS, "dataset_fingerprints", "metric_signatures", "torch_version")
    for rows, settings in runs.values():
        verify_pairs(baseline, rows)
        for key in shared_keys:
            if settings[key] != matched[key]:
                raise ValueError(f"saved prediction runs differ in {key}")
    training = {
        "lora": selected_training(args.lora_training, "lora", runs["lora_13485"][1], audit),
        "partial": selected_training(args.partial_training, "partial", runs["partial_13485"][1], audit),
    }
    for key in ("precision", "gpu", "effective_batch_size", "seed", "ordered_examples_sha256"):
        if training["lora"][key] != training["partial"][key]:
            raise ValueError(f"the new training runs differ in {key}")
    scores = {name: settings["routes"]["direct"] for name, (_, settings) in runs.items()}
    comparisons = {}
    for left, right in (("baseline", "lora_13485"), ("baseline", "partial_13485"),
                        ("lora_13485", "partial_13485"), ("lora_5000", "lora_13485")):
        comparisons[f"{right}_minus_{left}"] = {
            "delta": {metric: round(scores[right][metric] - scores[left][metric], 6) for metric in ("bleu", "chrf")},
            "paired_confidence_intervals": paired_intervals(runs[left][0], runs[right][0], args.bootstrap),
        }
    return {
        "evidence_status": "genuine",
        "software": {"python": ".".join(map(str, sys.version_info[:3])),
                     **{name: version(name) for name in ("torch", "transformers", "peft", "rapidfuzz",
                                                        "sacrebleu", "numpy", "safetensors")}},
        "preparation": audit, "training": training,
        "evaluation": {
            "matched_settings": {key: matched[key] for key in (*MATCHED_SETTINGS, "dataset_fingerprints", "torch_version")},
            "metric_signatures": matched["metric_signatures"], "scale": matched["scale"],
            "scores": scores, "comparisons": comparisons,
            "output_sha256": {name: settings["output_sha256"] for name, (_, settings) in runs.items()},
            "timings_seconds": {name: {key: settings[key] for key in ("model_load_seconds", "generation_seconds")}
                                for name, (_, settings) in runs.items()},
            "checkpoint_selection": "Validation loss on the 250 OPUS validation pairs",
            "previous_devtest_evidence": ["13.870266 BLEU / 48.331987 chrF for original NLLB",
                                          "14.775573 BLEU / 50.705572 chrF for 5,000-pair Wikimedia LoRA"],
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("splits", "baseline", "previous-lora", "lora", "partial", "lora-training", "partial-training", "output"):
        parser.add_argument(f"--{field}", required=True, type=Path)
    parser.add_argument("--bootstrap", default=2000, type=int)
    args = parser.parse_args()
    try:
        if args.bootstrap <= 0:
            raise ValueError("use a positive number of paired bootstrap draws")
        if args.output.exists():
            raise ValueError("choose a new aggregate output path")
        evidence = comparison(args)
        with args.output.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps(evidence["evaluation"]["scores"], indent=2))
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
