"""Validate and compare saved direct forward NLLB and LoRA benchmark outputs."""

import argparse
import hashlib
import json
from pathlib import Path

from src.dataset.prepare import KAZAKH, MANIFEST, UZBEK, read_jsonl
from src.reverse.expanded import verify_pairs
from src.reverse.run import require_committed_manifest, score

MATCHED_SETTINGS = (
    "dataset", "dataset_revision", "model", "model_revision", "source_lang", "target_lang",
    "direction", "split", "route", "sentence_pairs", "frozen_manifest_sha256", "frozen_manifest_commit",
    "seed", "num_beams", "max_new_tokens", "do_sample", "device", "batch_size", "precision",
)


def read_run(path, ids, adapter):
    settings = json.loads(path.with_suffix(".settings.json").read_bytes())
    if settings.get("adapter") is not adapter:
        raise ValueError(f"{path.name}: unexpected adapter flag")
    if hashlib.sha256(path.read_bytes()).hexdigest() != settings.get("output_sha256"):
        raise ValueError(f"{path.name}: output hash differs from its settings")
    rows = list(read_jsonl(path))
    if [row["id"] for row in rows] != ids or settings.get("ids") != ids:
        raise ValueError(f"{path.name}: ordered IDs differ from the frozen manifest")
    if settings.get("sentence_pairs") != len(ids):
        raise ValueError(f"{path.name}: settings count differs from the frozen manifest")
    rescored = score(rows, {"direct": "translation"})
    if any(settings.get(key) != value for key, value in rescored.items()):
        raise ValueError(f"{path.name}: the saved scores or signatures could not be reproduced")
    return rows, settings


def paired_intervals(baseline, adapted, samples, seed=42):
    import numpy as np
    from sacrebleu.metrics import BLEU, CHRF

    references = [[row["reference"] for row in baseline]]
    metrics = {"bleu": BLEU(tokenize="13a", smooth_method="exp"),
               "chrf": CHRF(char_order=6, word_order=0, beta=2)}
    intervals = {}
    for name, metric in metrics.items():
        base_stats, lora_stats = [np.asarray(metric._extract_corpus_statistics(
            [row["translation"] for row in run], references
        )) for run in (baseline, adapted)]
        random = np.random.default_rng(seed)
        deltas = []
        for start in range(0, samples, 32):
            sampled = random.integers(0, len(baseline), size=(min(32, samples - start), len(baseline)))
            left = base_stats[sampled].sum(axis=1)
            right = lora_stats[sampled].sum(axis=1)
            for base, lora in zip(left, right, strict=True):
                deltas.append(metric._compute_score_from_stats(lora.tolist()).score -
                              metric._compute_score_from_stats(base.tolist()).score)
        intervals[name] = [round(float(value), 6) for value in np.percentile(deltas, [2.5, 97.5])]
    return {"method": "paired sentence bootstrap percentile interval", "confidence_level": 0.95,
            "samples": samples, "seed": seed, "delta_intervals": intervals}


def compare_saved(base_path, adapter_path, bootstrap=0):
    raw = MANIFEST.read_bytes()
    manifest = json.loads(raw)
    ids = manifest["ids"]
    baseline, base = read_run(base_path, ids, adapter=False)
    adapted, lora = read_run(adapter_path, ids, adapter=True)
    verify_pairs(baseline, adapted)
    if any(key not in base or base[key] != lora.get(key) for key in MATCHED_SETTINGS):
        raise ValueError("baseline and adapter settings differ")
    expected = (UZBEK, KAZAKH, "forward", "devtest", "direct", manifest["dataset_revision"],
                hashlib.sha256(raw).hexdigest(), require_committed_manifest(MANIFEST))
    actual = tuple(base[key] for key in ("source_lang", "target_lang", "direction", "split", "route",
                                         "dataset_revision", "frozen_manifest_sha256", "frozen_manifest_commit"))
    if actual != expected:
        raise ValueError("runs do not use the committed forward devtest protocol")
    routes = {name: settings["routes"]["direct"] for name, settings in (("baseline", base), ("lora", lora))}
    evidence = {
        "matched_settings": {key: base[key] for key in MATCHED_SETTINGS},
        "metric_signatures": base["metric_signatures"], "scale": base["scale"],
        "routes": routes,
        "delta_lora_minus_baseline": {metric: round(routes["lora"][metric] - routes["baseline"][metric], 6)
                                      for metric in ("bleu", "chrf")},
        "output_sha256": {"baseline": base["output_sha256"], "lora": lora["output_sha256"]},
    }
    if bootstrap:
        evidence["paired_confidence_intervals"] = paired_intervals(baseline, adapted, bootstrap)
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("adapter", type=Path)
    parser.add_argument("--bootstrap", type=int, default=0)
    args = parser.parse_args()
    if args.bootstrap < 0:
        parser.error("--bootstrap must be nonnegative")
    try:
        print(json.dumps(compare_saved(args.baseline, args.adapter, args.bootstrap), indent=2, ensure_ascii=False))
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
