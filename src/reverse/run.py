"""Run pinned NLLB baseline routes and score aligned translations with SacreBLEU."""

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from src.dataset.prepare import COMMIT, DATASET, KAZAKH, MANIFEST, ROOT, UZBEK, align, verify_manifest
from src.translate import BEAMS, MAX_NEW_TOKENS, MODEL, PIVOT, SEED

MODEL_REVISION = "f8d333a098d19b4fd9a8b18f94170487ad3f821d"
MODEL_SHA256 = "c266c2cfd19758b6d09c1fc31ecdf1e485509035f6b51dfe84f1ada83eefcc42"


def compare(rows, translate, source_lang, target_lang, direct_only=False, batch_size=1):
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        sources = [row[1] for row in batch]
        direct = translate(sources, source_lang, target_lang)
        if direct_only:
            for (identifier, source, reference), output in zip(batch, direct, strict=True):
                yield {"id": identifier, "source": source, "reference": reference, "translation": output}
            continue
        english = translate(sources, source_lang, PIVOT)
        ready = [text for text in english if text.strip()]
        pivots = iter(translate(ready, PIVOT, target_lang) if ready else [])
        for (identifier, source, reference), one_hop, intermediate in zip(batch, direct, english, strict=True):
            yield {"id": identifier, "source": source, "reference": reference, "direct": one_hop,
                   "pivot_en": intermediate, "pivot": next(pivots) if intermediate.strip() else ""}


def score(records, fields):
    from sacrebleu.metrics import BLEU, CHRF

    references = [[row["reference"] for row in records]]
    metrics = {"bleu": BLEU(tokenize="13a", smooth_method="exp"),
               "chrf": CHRF(char_order=6, word_order=0, beta=2)}
    results = {}
    for route, field in fields.items():
        hypotheses = [row[field] for row in records]
        results[route] = {name: round(metric.corpus_score(hypotheses, references).score, 6)
                          for name, metric in metrics.items()}
        results[route]["empty_outputs"] = sum(not hypothesis.strip() for hypothesis in hypotheses)
    return {"scale": "0–100 (higher is better)", "routes": results,
            "metric_signatures": {name: str(metric.get_signature()) for name, metric in metrics.items()}}


def require_committed_manifest(path):
    manifest_path = path.resolve().relative_to(ROOT).as_posix()
    allowed = (MANIFEST, MANIFEST.with_name("expanded-devtest.json"))
    if manifest_path not in {item.relative_to(ROOT).as_posix() for item in allowed}:
        raise ValueError("use a Task 02 manifest under results/02-data")
    check = subprocess.run(["git", "log", "-1", "--format=%H", "HEAD", "--", manifest_path],
                           cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()
    if not check:
        raise ValueError("commit the frozen devtest manifest before held-out inference")
    committed = subprocess.run(["git", "show", f"{check}:{manifest_path}"], cwd=ROOT,
                               check=True, capture_output=True).stdout
    if committed.replace(b"\r\n", b"\n") != path.read_bytes().replace(b"\r\n", b"\n"):
        raise ValueError("the on-disk manifest differs from the committed manifest")
    return check


def verify_local_checkpoint(directory, revision):
    if revision != MODEL_REVISION:
        raise ValueError("local checkpoint verification supports the team-pinned NLLB revision")
    with (directory / "pytorch_model.bin").open("rb") as weights:
        if hashlib.file_digest(weights, "sha256").hexdigest() != MODEL_SHA256:
            raise ValueError("local checkpoint weights do not match the pinned NLLB SHA-256")


def verify_adapter(directory, model_revision, dataset_revision, manifest_hash, manifest_commit):
    metadata = json.loads((directory / "task02-training.json").read_text(encoding="utf-8"))
    if metadata.get("evidence_status") != "genuine":
        raise ValueError("a fixture-trained adapter cannot be used for benchmark evaluation")
    if (metadata.get("model_revision"), metadata.get("dataset_revision")) != (model_revision, dataset_revision):
        raise ValueError("adapter provenance does not match requested revisions")
    if manifest_hash and (metadata.get("manifest_sha256"), metadata.get("manifest_commit")) != (
        manifest_hash, manifest_commit
    ):
        raise ValueError("the adapter was decontaminated against a different frozen benchmark")
    return metadata


def verify_adaptation_weights(directory, metadata, method, filename):
    expected = metadata.get("checkpoint_selection", {}).get("weights_sha256")
    if metadata.get("method") != method or not expected:
        raise ValueError(f"checkpoint lacks verified {method} training evidence")
    with (directory / filename).open("rb") as weights:
        measured = hashlib.file_digest(weights, "sha256").hexdigest()
    if measured != expected:
        raise ValueError(f"{method} checkpoint weights differ from the selected checkpoint hash")
    return measured


def verify_adaptation_direction(metadata, direction, source_lang, target_lang):
    coverage = metadata.get("direction_coverage")
    if coverage is None:
        if (direction, metadata.get("source_lang", UZBEK), metadata.get("target_lang", KAZAKH)) != (
            "forward", source_lang, target_lang
        ):
            raise ValueError("legacy adaptation evidence supports the documented forward direction")
        return
    settings = coverage.get(direction, {})
    if (settings.get("source_lang"), settings.get("target_lang")) != (source_lang, target_lang):
        raise ValueError(f"checkpoint was not trained for the {direction} language tags")


def load_translator(args, source_lang, target_lang):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, set_seed

    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable")
    set_seed(SEED)
    location = str(args.model_dir.resolve()) if args.model_dir else MODEL
    kwargs = {"local_files_only": bool(args.model_dir)}
    if not args.model_dir:
        kwargs["revision"] = args.model_revision
    else:
        verify_local_checkpoint(args.model_dir, args.model_revision)
    model = AutoModelForSeq2SeqLM.from_pretrained(location, **kwargs).to(args.device).eval()
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter, local_files_only=True).eval()
    if args.partial:
        from src.reverse.partial import load_partial_weights

        load_partial_weights(model, args.partial)
    tokenizers = {lang: AutoTokenizer.from_pretrained(location, src_lang=lang, **kwargs)
                  for lang in (source_lang, PIVOT)}
    target_ids = {lang: tokenizers[source_lang].convert_tokens_to_ids(lang) for lang in (PIVOT, target_lang)}
    if tokenizers[source_lang].unk_token_id in target_ids.values():
        raise ValueError("NLLB tokenizer lacks an expected language tag")

    @torch.inference_mode()
    def translate(texts, source, target):
        tokenizer = tokenizers[source]
        inputs = tokenizer(texts, padding=True, return_tensors="pt").to(args.device)
        tokens = model.generate(**inputs, forced_bos_token_id=target_ids[target], num_beams=BEAMS,
                                max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
        return tokenizer.batch_decode(tokens, skip_special_tokens=True)

    return translate, torch.__version__


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--dataset-revision", required=True)
    parser.add_argument("--split", choices=("dev", "devtest"), default="dev")
    parser.add_argument("--limit", type=int, default=10, help="Use 0 for the full split")
    parser.add_argument("--direction", choices=("reverse", "forward"), default="reverse")
    parser.add_argument("--direct-only", action="store_true", help="Generate the selected direction's Direct route")
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--model-revision", default=MODEL_REVISION)
    adaptation = parser.add_mutually_exclusive_group()
    adaptation.add_argument("--adapter", type=Path)
    adaptation.add_argument("--partial", type=Path, help="Selected final-two-decoder-block checkpoint")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if not all(COMMIT.fullmatch(revision) for revision in (args.dataset_revision, args.model_revision)):
            raise ValueError("dataset and model revisions must be resolved commit SHAs")
        if args.batch_size <= 0:
            raise ValueError("batch size must be positive")
        if args.limit < 0 or (args.split == "devtest" and args.limit):
            raise ValueError("devtest must use the entire frozen set (--limit 0)")
        if args.direction == "forward" and not args.direct_only:
            raise ValueError("the forward mode uses --direct-only")
        if (args.adapter or args.partial) and not args.direct_only:
            raise ValueError("adapted checkpoints require --direct-only")
        if args.partial and args.direction != "forward":
            raise ValueError("the partial fine-tuning checkpoint uses the forward direction")
        output = args.output.resolve()
        if not output.is_relative_to(ROOT / "runs") or output.suffix != ".jsonl":
            raise ValueError("write local JSONL only within the ignored runs/ directory")
        settings_path = output.with_suffix(".settings.json")
        if output.exists() or settings_path.exists():
            raise ValueError("choose an unused run path")
        rows, audit = align(args.data_dir, args.split)
        manifest_hash = manifest_commit = None
        if args.split == "devtest":
            manifest_hash = verify_manifest(MANIFEST, rows, audit, args.dataset_revision)
            manifest_commit = require_committed_manifest(MANIFEST)
        source_lang, target_lang = UZBEK, KAZAKH
        if args.direction == "reverse":
            source_lang, target_lang = target_lang, source_lang
            rows = [(identifier, kk, uz) for identifier, uz, kk in rows]
        adaptation_settings = {}
        if args.adapter or args.partial:
            checkpoint = args.adapter or args.partial
            metadata = verify_adapter(checkpoint, args.model_revision, args.dataset_revision, manifest_hash,
                                      manifest_commit)
            verify_adaptation_direction(metadata, args.direction, source_lang, target_lang)
            if args.partial:
                from src.reverse.partial import WEIGHTS

                weight_hash = verify_adaptation_weights(checkpoint, metadata, "partial", WEIGHTS)
                adaptation_settings = {"adaptation_method": "partial", "adaptation_checkpoint_sha256": weight_hash}
            elif "method" in metadata:
                weight_hash = verify_adaptation_weights(checkpoint, metadata, "lora", "adapter_model.safetensors")
                adaptation_settings = {"adaptation_method": "lora", "adaptation_checkpoint_sha256": weight_hash}
            if "training_direction" in metadata:
                adaptation_settings["adaptation_training_direction"] = metadata["training_direction"]
        if args.limit:
            rows = rows[:args.limit]
        start = perf_counter()
        translate, torch_version = load_translator(args, source_lang, target_lang)
        model_load_seconds = perf_counter() - start
        start = perf_counter()
        records = list(compare(rows, translate, source_lang, target_lang, args.direct_only, args.batch_size))
        generation_seconds = perf_counter() - start
        metrics = score(records, {"direct": "translation"} if args.direct_only else {"direct": "direct", "pivot": "pivot"})
        payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records).encode("utf-8")
        settings = {
            "created_at": datetime.now(timezone.utc).isoformat(), "dataset": DATASET,
            "dataset_revision": args.dataset_revision, "dataset_fingerprints": audit["sha256"],
            "model": MODEL, "model_revision": args.model_revision, "adapter": bool(args.adapter),
            "source_lang": source_lang, "target_lang": target_lang, "pivot_lang": PIVOT,
            "direction": args.direction, "split": args.split, "sentence_pairs": len(records),
            "ids": [row["id"] for row in records], "frozen_manifest_sha256": manifest_hash,
            "frozen_manifest_commit": manifest_commit, "output_sha256": hashlib.sha256(payload).hexdigest(),
            "seed": SEED, "num_beams": BEAMS, "max_new_tokens": MAX_NEW_TOKENS,
            "do_sample": False, "device": args.device, "torch_version": torch_version,
            "batch_size": args.batch_size, "precision": "float32",
            "latency_method": "perf_counter around model loading and batched generation, including tokenization and decode",
            "model_load_seconds": round(model_load_seconds, 4), "generation_seconds": round(generation_seconds, 4),
            **adaptation_settings, **metrics,
        }
        if args.direct_only:
            settings["route"] = "direct"
        else:
            settings["empty_pivot_intermediates"] = sum(not row["pivot_en"].strip() for row in records)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("xb") as stream:
            stream.write(payload)
        with settings_path.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(settings, indent=2, ensure_ascii=False) + "\n")
        print(json.dumps({"count": len(records), **metrics}, ensure_ascii=False, indent=2))
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
