"""Translate the same benchmark records with a secondary translation system."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from src.forward.score import check_holdout, read_records
from src.translate import BEAMS, COMMIT_SHA, MAX_NEW_TOKENS, SEED, SOURCE, TARGET

MODELS = {
    "m2m100": ("facebook/m2m100_418M",),
    "opus": ("Helsinki-NLP/opus-mt-trk-en", "Helsinki-NLP/opus-mt-en-trk"),
}
CODES = {"forward": ("uz", "kk", "kaz_Cyrl"), "reverse": ("kk", "uz", "uzb_Latn")}


def translate_record(source, direct, first_hop, second_hop):
    start = perf_counter()
    if direct is not None:
        return {"translation": direct(source)}, perf_counter() - start
    english = first_hop(source)
    return {
        "translation": second_hop(english) if english.strip() else "",
        "pivot_en": english,
    }, perf_counter() - start


def load_system(args):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, set_seed

    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable on this machine")
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("Apple Metal acceleration is unavailable on this machine")
    set_seed(SEED)
    source, target, target_script = CODES[args.direction]
    models = []
    for repository, revision in zip(MODELS[args.system], args.revision, strict=True):
        tokenizer = AutoTokenizer.from_pretrained(repository, revision=revision)
        model = AutoModelForSeq2SeqLM.from_pretrained(repository, revision=revision)
        models.append((tokenizer, model.to(args.device).eval()))

    @torch.inference_mode()
    def generate(index, text, source_lang=None, target_lang=None):
        tokenizer, model = models[index]
        forced = {}
        if source_lang is not None:
            tokenizer.src_lang = source_lang
            forced["forced_bos_token_id"] = tokenizer.get_lang_id(target_lang)
        encoded = tokenizer(text, return_tensors="pt").to(args.device)
        generated = model.generate(
            **encoded, **forced, num_beams=BEAMS,
            max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
        )
        return tokenizer.decode(generated[0], skip_special_tokens=True)

    revisions = [
        getattr(model.config, "_commit_hash", None) or revision
        for (_, model), revision in zip(models, args.revision, strict=True)
    ]
    if args.system == "opus":
        if f">>{target_script}<<" not in models[1][0].supported_language_codes:
            raise ValueError(f"OPUS target tokenizer lacks the {target_script} token")
        return (
            None,
            lambda s: generate(0, s),
            lambda s: generate(1, f">>{target_script}<< {s}"),
            revisions,
        )
    if args.route == "direct":
        return lambda s: generate(0, s, source, target), None, None, revisions
    return (
        None,
        lambda s: generate(0, s, source, "en"),
        lambda s: generate(0, s, "en", target),
        revisions,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--settings", type=Path, required=True)
    parser.add_argument("--system", choices=MODELS, required=True)
    parser.add_argument("--route", choices=("direct", "pivot"), default="pivot")
    parser.add_argument("--direction", choices=CODES, default="forward")
    parser.add_argument("--revision", action="append", required=True,
                        help="Pinned checkpoint SHA; repeat for OPUS in hop order.")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.system == "opus" and args.route != "pivot":
        parser.error("OPUS is a two-checkpoint English-pivot route")
    if len(args.revision) != len(MODELS[args.system]) or any(
        COMMIT_SHA.fullmatch(revision) is None for revision in args.revision
    ):
        parser.error("pass one immutable checkpoint SHA per model, in hop order")
    settings_path = args.output.with_suffix(".settings.json")
    if args.output.resolve() in {args.baseline.resolve(), args.settings.resolve()} or (
        settings_path.resolve() in {args.baseline.resolve(), args.settings.resolve()}
    ):
        parser.error("choose an output path separate from the baseline input")
    if args.output.exists() or settings_path.exists():
        parser.error("output path already exists; pick a new run filename")

    try:
        rows, baseline_digest = read_records(args.baseline)
        settings = json.loads(args.settings.read_text(encoding="utf-8"))
        if not isinstance(settings, dict) or settings.get("split") not in ("dev", "devtest"):
            raise ValueError("baseline settings must describe dev or devtest")
        if settings.get("sentence_pairs") != len(rows):
            raise ValueError("baseline settings count differs from the records")
        expected = (SOURCE, TARGET) if args.direction == "forward" else (TARGET, SOURCE)
        recorded = (settings.get("source_lang", SOURCE), settings.get("target_lang", TARGET))
        if recorded != expected:
            raise ValueError("baseline source and target do not match --direction")
        if settings.get("split") == "devtest":
            if args.manifest is None:
                raise ValueError("--manifest is required for devtest")
            frozen_digest = check_holdout(args.manifest, rows, settings)
        else:
            if args.manifest is not None:
                raise ValueError("--manifest only applies to devtest")
            frozen_digest = None

        start = perf_counter()
        direct, first, second, revisions = load_system(args)
        loading_seconds = perf_counter() - start
        elapsed = 0.0
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_suffix(".jsonl.tmp")
        with temporary.open("w", encoding="utf-8") as stream:
            for item in rows:
                result, seconds = translate_record(item["source"], direct, first, second)
                elapsed += seconds
                row = {key: item[key] for key in ("id", "source", "reference")}
                stream.write(json.dumps({**row, **result}, ensure_ascii=False) + "\n")
        settings_path.write_text(json.dumps({
            "created_at": datetime.now(timezone.utc).isoformat(),
            "system": args.system,
            "models": dict(zip(MODELS[args.system], revisions, strict=True)),
            "route": args.route,
            "direction": args.direction,
            "source_lang": expected[0],
            "target_lang": expected[1],
            "dataset": settings.get("dataset"),
            "dataset_revision": settings.get("dataset_revision"),
            "split": settings["split"],
            "sentence_pairs": len(rows),
            "baseline_sha256": baseline_digest,
            "frozen_manifest_sha256": frozen_digest,
            "device": args.device,
            "seed": SEED,
            "num_beams": BEAMS,
            "max_new_tokens": MAX_NEW_TOKENS,
            "model_load_seconds": round(loading_seconds, 4),
            "generation_seconds": round(elapsed, 4),
            "items_per_second": round(len(rows) / elapsed, 4),
        }, indent=2) + "\n", encoding="utf-8")
        temporary.replace(args.output)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")

    print(args.output)


if __name__ == "__main__":
    main()
