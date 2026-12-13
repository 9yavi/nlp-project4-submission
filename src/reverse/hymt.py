"""Evaluate pinned local Hy-MT3 Direct and English-pivot translation."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from src.dataset.expanded import file_hash
from src.dataset.prepare import KAZAKH, MANIFEST, ROOT, UZBEK, align, verify_manifest
from src.reverse.audit import script_counts
from src.reverse.expanded import SUBSET
from src.reverse.run import require_committed_manifest, score
from src.translate import PIVOT, SEED

MODEL = "tencent/Hy-MT3-1.8B"
REVISION = "3e6f986e50bc409f31168973183bf653b236174d"
WEIGHTS_SHA256 = "60f9eeed302c887606f4fee9e96a3113b751123a5132651fdcfd39f2a82bf9f6"
LANGUAGES = {UZBEK: "Northern Uzbek in Latin script", KAZAKH: "Kazakh in Cyrillic script", PIVOT: "English"}
SCRIPTS = {UZBEK: "Latin", KAZAKH: "Cyrillic", PIVOT: "Latin"}
PROMPT = ("Translate the following text from {source} into {target}. "
          "Write the translation in {script} script throughout, even if the source uses a different alphabet. "
          "Return only the translation.\n\n{text}")
MAX_TOKENS = 128


def translate(model, tokenizer, texts, source, target, batch_size):
    import torch

    translations = []
    for start in range(0, len(texts), batch_size):
        prompts = []
        for sentence in texts[start:start + batch_size]:
            prompt = PROMPT.format(source=LANGUAGES[source], target=LANGUAGES[target], script=SCRIPTS[target],
                                   text=sentence)
            prompts.append(tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                                         tokenize=False, add_generation_prompt=True))
        tokens = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            outputs = model.generate(**tokens, do_sample=False, num_beams=1, max_new_tokens=MAX_TOKENS,
                                     repetition_penalty=1.05, pad_token_id=tokenizer.pad_token_id)
        generated = outputs[:, tokens["input_ids"].shape[1]:]
        translations.extend(text.strip() for text in tokenizer.batch_decode(generated, skip_special_tokens=True))
    return translations


def evaluate(model, tokenizer, rows, source, target, batch, destination):
    texts = [text for _, text, _ in rows]
    start = perf_counter()
    direct = translate(model, tokenizer, texts, source, target, batch)
    direct_seconds = perf_counter() - start
    start = perf_counter()
    english = translate(model, tokenizer, texts, source, PIVOT, batch)
    nonempty = [text for text in english if text]
    second = iter(translate(model, tokenizer, nonempty, PIVOT, target, batch))
    pivot = [next(second) if text else "" for text in english]
    records = [{"id": identifier, "source": text, "reference": ref, "direct": direct_text,
                "pivot_en": intermediate, "pivot": pivot_text}
               for (identifier, text, ref), direct_text, intermediate, pivot_text in
               zip(rows, direct, english, pivot, strict=True)]
    timing = {"direct": round(direct_seconds, 4), "pivot_both_legs": round(perf_counter() - start, 4)}
    with destination.open("x", encoding="utf-8", newline="\n") as stream:
        for row in records:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    groups = {"direct": direct, "pivot": pivot, "english_intermediate": english}
    scripts = {name: script_counts(items) for name, items in groups.items()}
    expected = "cyrillic_only" if target == KAZAKH else "latin_only"
    failures = {name: len(rows) - counts["latin_only" if name == "english_intermediate" else expected]
                for name, counts in scripts.items()}
    return {"source_lang": source, "target_lang": target, "count": len(rows), "generation_seconds": timing,
            "predictions_sha256": file_hash(destination), "script_counts": scripts,
            "outputs_not_exclusively_expected_script": failures,
            **score(records, {"direct": "direct", "pivot": "pivot"})}


def baseline_scores(subset_hash):
    forward = json.loads((ROOT / "results/01-forward/metrics.json").read_bytes())
    reverse = json.loads((ROOT / "results/02-reverse/metrics.json").read_bytes())
    matched = {"forward": forward["held_out_matched_100"]["nllb"],
               "reverse": reverse["genuine_held_out"]["matched_expanded"]["nllb"]}
    if any(run["frozen_manifest_sha256"] != subset_hash or run["sentence_pairs"] != 100
           for run in matched.values()):
        raise ValueError("the published NLLB comparisons use a different 100-ID manifest")
    return {direction: {route: {metric: scores[metric] for metric in ("bleu", "chrf", "empty_outputs")}
                        for route, scores in run["routes"].items()} for direction, run in matched.items()}


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--allow-dev-script-failures", action="store_true",
                        help="Retain measured script failures and continue to the matched test")
    args = parser.parse_args()
    if args.batch_size < 1 or not torch.cuda.is_available():
        parser.error("requires a positive batch size and CUDA")
    if args.output.exists() or not args.output.resolve().is_relative_to(ROOT / "runs"):
        parser.error("use a new local directory below runs/")
    subset = json.loads(SUBSET.read_bytes())
    revision = subset["dataset_revision"]
    frozen, audit = align(args.data_dir, "devtest")
    manifest_hash = verify_manifest(MANIFEST, frozen, audit, revision)
    if (subset["ids"] != [row[0] for row in frozen[:100]]
            or require_committed_manifest(SUBSET) != require_committed_manifest(MANIFEST)):
        parser.error("the committed subset differs from the first 100 frozen IDs")
    dev, _ = align(args.data_dir, "dev")
    set_seed(SEED)
    weights_hash = file_hash(args.model_dir / "model.safetensors")
    if weights_hash != WEIGHTS_SHA256:
        parser.error("model weights do not match the pinned Hub SHA-256")
    subset_hash = file_hash(SUBSET)
    baseline = baseline_scores(subset_hash)
    start = perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, local_files_only=True, dtype=torch.bfloat16,
                                               attn_implementation="sdpa").to("cuda").eval()
    load_seconds = round(perf_counter() - start, 4)
    args.output.mkdir(parents=True)
    summary = {"model": MODEL, "model_revision": REVISION, "weights_sha256": weights_hash,
               "dataset_revision": revision, "manifest_sha256": manifest_hash, "subset_sha256": subset_hash,
               "prompt": PROMPT, "language_names": LANGUAGES, "target_scripts": SCRIPTS,
               "allow_dev_script_failures": args.allow_dev_script_failures, "seed": SEED, "batch_size": args.batch_size,
               "device": torch.cuda.get_device_name(), "dtype": "bfloat16", "num_beams": 1, "do_sample": False,
               "repetition_penalty": 1.05, "max_new_tokens": MAX_TOKENS, "model_load_seconds": load_seconds,
               "software": {name: version(name) for name in ("torch", "transformers", "sacrebleu")},
               "matched_nllb_baseline": baseline}
    for phase, pairs in (("dev", dev[:10]), ("devtest", frozen[:100])):
        summary[phase] = {}
        for direction, tags, rows in (("forward", (UZBEK, KAZAKH), pairs),
                                      ("reverse", (KAZAKH, UZBEK), [(i, k, u) for i, u, k in pairs])):
            evidence = evaluate(model, tokenizer, rows, *tags, args.batch_size,
                                args.output / f"{phase}-{direction}.jsonl")
            summary[phase][direction] = evidence
            print(json.dumps({"split": phase, "direction": direction, **evidence}), flush=True)
        (args.output / f"{phase}-aggregate.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        if phase == "dev" and not args.allow_dev_script_failures and any(failures > len(pairs) / 2
                                  for item in summary[phase].values()
                                  for failures in item["outputs_not_exclusively_expected_script"].values()):
            parser.exit(1, "The dev check found a majority of script failures in at least one route.\n")


if __name__ == "__main__":
    main()
