"""Re-score the saved reverse runs and audit alignment, tags, and output scripts."""

import argparse
import hashlib
import json
import unicodedata
from importlib.metadata import version
from pathlib import Path

from src.dataset.prepare import KAZAKH, MANIFEST, UZBEK, align, read_jsonl, verify_manifest
from src.reverse.expanded import SUBSET, SYSTEMS
from src.reverse.run import MODEL_REVISION, require_committed_manifest, score
from src.translate import BEAMS, MAX_NEW_TOKENS, MODEL, PIVOT, SEED


def script_counts(texts):
    counts = dict.fromkeys(("latin_only", "cyrillic_only", "mixed_or_other", "no_letters", "empty"), 0)
    for text in texts:
        if not text.strip():
            counts["empty"] += 1
            continue
        scripts = {unicodedata.name(ch, "OTHER").split()[0] for ch in text
                   if unicodedata.category(ch) in {"Lu", "Ll", "Lt", "Lo"}}
        if not scripts:
            counts["no_letters"] += 1
        elif scripts == {"LATIN"}:
            counts["latin_only"] += 1
        elif scripts == {"CYRILLIC"}:
            counts["cyrillic_only"] += 1
        else:
            counts["mixed_or_other"] += 1
    return counts


def audit_run(path, expected, revision, manifest, model, fields, pivot_field=None):
    sidecar = json.loads(path.with_suffix(".settings.json").read_bytes())
    rows = list(read_jsonl(path))
    if [(row["id"], row["source"], row["reference"]) for row in rows] != expected:
        raise ValueError(f"{path.name}: ordered IDs or source/reference text differ from pinned FLORES+")
    expected_metadata = (KAZAKH, UZBEK, "devtest", revision, len(expected), SEED, BEAMS, MAX_NEW_TOKENS)
    metadata = tuple(sidecar[k] for k in ("source_lang", "target_lang", "split", "dataset_revision",
                                        "sentence_pairs", "seed", "num_beams", "max_new_tokens"))
    if sidecar.get("direction") != "reverse" or metadata != expected_metadata:
        raise ValueError(f"{path.name}: reverse language tags or scoring protocol differ")
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != sidecar["frozen_manifest_sha256"]:
        raise ValueError(f"{path.name}: frozen manifest hash differs")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if model == "nllb":
        if sidecar.get("output_sha256") != digest or sidecar.get("model_revision") != MODEL_REVISION:
            raise ValueError(f"{path.name}: NLLB prediction digest or checkpoint differs")
        if sidecar.get("model") != MODEL or sidecar.get("pivot_lang") != PIVOT or sidecar.get("do_sample") is not False:
            raise ValueError(f"{path.name}: NLLB model, pivot tag or sampling differs")
        checkpoints = {MODEL: MODEL_REVISION}
        tags = [KAZAKH, PIVOT, UZBEK]
    else:
        if (tuple(sidecar["models"].values()) != tuple(SYSTEMS[model]) or
            sidecar.get("system") != model or sidecar.get("route") != next(iter(fields))):
            raise ValueError(f"{path.name}: secondary model or route differs")
        checkpoints = sidecar["models"]
        tags = ["kk", "uz"] if model == "m2m100" else ["kaz_Cyrl", "trk→en", ">>uzb_Latn<<"]
        if model == "m2m100" and pivot_field:
            tags.insert(1, "en")
    scripts = {name: script_counts(row[field] for row in rows) for name, field in fields.items()}
    if pivot_field:
        scripts["english_intermediate"] = script_counts(row[pivot_field] for row in rows)
    rescored = score(rows, fields)
    return {
        "count": len(rows), "predictions_sha256": digest, "verified_source_and_target_tags": [KAZAKH, UZBEK],
        "runner_language_controls": tags, "model_checkpoints": checkpoints,
        "decoding": {"seed": SEED, "num_beams": BEAMS, "max_new_tokens": MAX_NEW_TOKENS,
                     "do_sample": False, "batch_size": sidecar.get("batch_size", 1), "device": sidecar["device"]},
        "timing": {"model_load_seconds": sidecar.get("model_load_seconds"),
                   "generation_seconds": sidecar.get("generation_seconds")},
        "script_counts": scripts, **rescored,
    }


def audit_reverse(data, runs):
    if version("sacrebleu") != "2.6.0":
        raise ValueError("the final audit requires SacreBLEU 2.6.0")
    full_manifest = json.loads(MANIFEST.read_bytes())
    subset_manifest = json.loads(SUBSET.read_bytes())
    revision = full_manifest["dataset_revision"]
    rows, alignment = align(data, "devtest")
    manifest_hash = verify_manifest(MANIFEST, rows, alignment, revision)
    freeze = require_committed_manifest(MANIFEST)
    if require_committed_manifest(SUBSET) != freeze or subset_manifest["ids"] != full_manifest["ids"][:100]:
        raise ValueError("the committed 100-ID subset no longer matches the original frozen order")
    expected = [(identifier, kk, uz) for identifier, uz, kk in rows]
    subset = runs / "expanded-devtest-100"
    paired_fields = {"direct": "direct", "pivot": "pivot"}
    full = audit_run(runs / "nllb-devtest-1012.jsonl", expected, revision, MANIFEST, "nllb", paired_fields, "pivot_en")
    if list(read_jsonl(subset / "nllb-matched.jsonl")) != list(read_jsonl(runs / "nllb-devtest-1012.jsonl"))[:100]:
        raise ValueError("matched NLLB predictions do not exactly match the corresponding full-run predictions")
    matched = {"nllb": audit_run(subset / "nllb-matched.jsonl", expected[:100], revision, SUBSET,
                                "nllb", paired_fields, "pivot_en")}
    matched["nllb"]["timing"] = {"scope": "No separate generation. Re-scored from the full run."}
    for model, route in (("m2m100", "direct"), ("m2m100", "pivot"), ("opus", "pivot")):
        name = f"{model}-{route}"
        matched[name] = audit_run(subset / f"{name}.jsonl", expected[:100], revision, SUBSET, model,
                                  {route: "translation"}, "pivot_en" if route == "pivot" else None)
    return {"sacrebleu_version": "2.6.0", "frozen_manifest_commit": freeze,
            "full_manifest_sha256": manifest_hash, "subset_manifest_sha256": hashlib.sha256(SUBSET.read_bytes()).hexdigest(),
            "dataset_revision": revision, "full_nllb": full, "matched_100": matched,
            "script_method": "Unicode letter names (Lu/Ll/Lt/Lo); modifier letters such as Uzbek apostrophes are ignored. This checks script, not language identity."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs/reverse"))
    args = parser.parse_args()
    print(json.dumps(audit_reverse(args.data_dir, args.runs_dir), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
