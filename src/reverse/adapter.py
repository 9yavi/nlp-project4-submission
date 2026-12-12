"""Train a tagged forward NLLB LoRA adapter on an authorized parallel corpus."""

import argparse
import hashlib
import json
import random
from collections import Counter
from datetime import datetime, timezone
from itertools import zip_longest
from pathlib import Path
from time import perf_counter

from src.dataset.prepare import (COMMIT, KAZAKH, MANIFEST, ROOT, UZBEK, align, fixture_alignment,
                                 normalize, read_jsonl, verify_manifest)
from src.reverse.run import MODEL_REVISION, require_committed_manifest, verify_local_checkpoint
from src.translate import MODEL, SEED

NEAR_THRESHOLD = 90


def has_near_match(text, references):
    from rapidfuzz import fuzz, process

    return process.extractOne(text, references, scorer=fuzz.ratio, score_cutoff=NEAR_THRESHOLD) is not None


def filter_corpus(uzbek_path, kazakh_path, benchmark, matches):
    """Remove benchmark matches on either side, then deduplicate normalized pairs."""
    with uzbek_path.open(encoding="utf-8-sig") as uzbek, kazakh_path.open(encoding="utf-8-sig") as kazakh:
        return screen_pairs(zip_longest(uzbek, kazakh), benchmark, matches)


def screen_pairs(pairs, benchmark, matches):
    eval_uz, eval_kk = (set(normalize(row[column]) for row in benchmark) for column in (1, 2))
    filtered, seen, counts = [], set(), Counter()
    for uz, kk in pairs:
        if uz is None or kk is None:
            raise ValueError("parallel files have a different number of source and target lines")
        counts["input"] += 1
        pair = normalize(uz), normalize(kk)
        if not all(pair):
            counts["empty"] += 1
        elif pair[0] in eval_uz or pair[1] in eval_kk:
            counts["exact_overlap"] += 1
        elif pair in seen:
            counts["duplicates"] += 1
        else:
            seen.add(pair)
            if matches(pair[0], eval_uz) or matches(pair[1], eval_kk):
                counts["near_overlap"] += 1
            else:
                filtered.append((uz.strip(), kk.strip()))
    counts["eligible"] = len(filtered)
    return filtered, {key: counts[key] for key in ("input", "empty", "exact_overlap", "duplicates",
                                                  "near_overlap", "eligible")}


def disjoint_training(pairs, validation, matches):
    validation_uz, validation_kk = ({normalize(pair[column]) for pair in validation} for column in (0, 1))
    disjoint = []
    excluded = {"exact": 0, "near": 0}
    for uzbek, kazakh in pairs:
        uz, kk = normalize(uzbek), normalize(kazakh)
        if uz in validation_uz or kk in validation_kk:
            excluded["exact"] += 1
        elif matches(uz, validation_uz) or matches(kk, validation_kk):
            excluded["near"] += 1
        else:
            disjoint.append((uzbek, kazakh))
    return disjoint, excluded


def train(args, pairs, output, validation=()):
    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq,
                              Seq2SeqTrainer, Seq2SeqTrainingArguments, set_seed)

    if not torch.cuda.is_available():
        raise ValueError("adapter training needs a CUDA-capable PyTorch environment")
    set_seed(SEED)
    location = str(args.model_dir.resolve()) if args.model_dir else MODEL
    options = {"local_files_only": True} if args.model_dir else {"revision": args.model_revision}
    if args.model_dir:
        verify_local_checkpoint(args.model_dir, args.model_revision)
    tokenizer = AutoTokenizer.from_pretrained(location, src_lang=UZBEK, tgt_lang=KAZAKH, **options)
    target_id = tokenizer.convert_tokens_to_ids(KAZAKH)
    source_id = tokenizer.convert_tokens_to_ids(UZBEK)
    if tokenizer.unk_token_id in (target_id, source_id):
        raise ValueError("checkpoint tokenization lacks an Uzbek or Kazakh language tag")
    tokenizer_probe = tokenizer(pairs[0][0], text_target=pairs[0][1], max_length=128, truncation=True)
    if source_id not in tokenizer_probe["input_ids"] or target_id not in tokenizer_probe["labels"]:
        raise ValueError("tokenized training pair is missing its explicit language tags")
    model = AutoModelForSeq2SeqLM.from_pretrained(location, **options)
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM, r=8, lora_alpha=16,
                                            lora_dropout=0.05, target_modules=["q_proj", "v_proj"]))
    def examples(bitext):
        return [tokenizer(uz, text_target=kk, max_length=128, truncation=True) for uz, kk in bitext]

    selection = {}
    if validation:
        selection = {"eval_strategy": "steps", "eval_steps": args.eval_steps, "save_steps": args.eval_steps,
                     "load_best_model_at_end": True, "metric_for_best_model": "eval_loss",
                     "greater_is_better": False, "save_total_limit": 2, "per_device_eval_batch_size": 2}
    trainer = Seq2SeqTrainer(
        model=model, train_dataset=examples(pairs), eval_dataset=examples(validation) if validation else None,
        processing_class=tokenizer,
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model),
        args=Seq2SeqTrainingArguments(
            output_dir=str(output / "selection-checkpoints" if validation else output),
            max_steps=args.steps, per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps, learning_rate=2e-4, seed=SEED,
            fp16=True, gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
            save_strategy="steps" if validation else "no", report_to=[],
            logging_steps=args.eval_steps if validation else 1, dataloader_pin_memory=False, **selection,
        ),
    )
    started = perf_counter()
    result = trainer.train()
    model.save_pretrained(output)
    tokenizer.save_pretrained(output)
    metrics = {"train_loss": result.training_loss, "steps_completed": result.global_step,
               "runtime_seconds": round(perf_counter() - started, 4), "gpu": torch.cuda.get_device_name(0),
               "torch_version": torch.__version__, "trainable_parameters": model.get_nb_trainable_parameters()[0],
               "epoch": trainer.state.epoch,
               "trainer_runtime_seconds": result.metrics["train_runtime"],
               "samples_per_second": result.metrics["train_samples_per_second"],
               "steps_per_second": result.metrics["train_steps_per_second"]}
    if validation:
        metrics["checkpoint_selection"] = {
            "metric": "eval_loss", "best_checkpoint": Path(trainer.state.best_model_checkpoint).name,
            "best_loss": trainer.state.best_metric,
            "validation_history": [{"step": row["step"], "eval_loss": row["eval_loss"]}
                                   for row in trainer.state.log_history if "eval_loss" in row],
        }
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--dataset-revision")
    parser.add_argument("--corpus-revision")
    parser.add_argument("--corpus", default="Sanatbek/uzbek-kazakh-parallel-corpora")
    parser.add_argument("--license-evidence", help="Citation for confirmed corpus training rights")
    parser.add_argument("--uzbek", type=Path)
    parser.add_argument("--kazakh", type=Path)
    parser.add_argument("--validation-uzbek", type=Path)
    parser.add_argument("--validation-kazakh", type=Path)
    parser.add_argument("--eval-steps", type=int, default=10)
    parser.add_argument("--smoke-fixture", action="store_true", help="Use solely the checked-in synthetic fixture")
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--model-revision", default=MODEL_REVISION)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--train-count", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        if not COMMIT.fullmatch(args.model_revision) or min(
            args.steps, args.train_count, args.batch_size, args.gradient_accumulation_steps
        ) <= 0:
            raise ValueError("use a resolved model SHA and positive training sizes")
        output = args.output.resolve()
        if not output.is_relative_to(ROOT / "checkpoints") or output.exists():
            raise ValueError("choose a new directory under the ignored checkpoints/ directory")
        production = (args.data_dir, args.dataset_revision, args.corpus_revision,
                      args.license_evidence, args.uzbek, args.kazakh)
        validation_files = (args.validation_uzbek, args.validation_kazakh)
        if any(validation_files) and (not all(validation_files) or args.eval_steps <= 0 or
                                     args.steps % args.eval_steps):
            raise ValueError("validation requires both files and an evaluation interval that divides training steps")
        if args.smoke_fixture:
            if any(production) or any(validation_files):
                raise ValueError("fixture mode does not take licensed-corpus or benchmark parameters")
            fixture = ROOT / "tests/fixtures/translations.jsonl"
            fixture_alignment(fixture)
            pairs = [(row["source"], row["reference"]) for row in read_jsonl(fixture)][:args.train_count]
            evidence = {"evidence_status": "synthetic", "fixture": "tests/fixtures/translations.jsonl",
                        "train_count": len(pairs), "model_revision": args.model_revision,
                        "requested_steps": args.steps, **train(args, pairs, output)}
            (output / "task02-training.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(evidence, indent=2))
            return
        if not all(production) or not args.license_evidence.strip() or not all(
            COMMIT.fullmatch(rev) for rev in (args.dataset_revision, args.corpus_revision)
        ):
            raise ValueError("genuine training requires both commit SHAs, parallel files and a rights citation")
        dev, _ = align(args.data_dir, "dev")
        heldout, audit = align(args.data_dir, "devtest")
        frozen_hash = verify_manifest(MANIFEST, heldout, audit, args.dataset_revision)
        frozen_commit = require_committed_manifest(MANIFEST)

        eligible, counts = filter_corpus(args.uzbek, args.kazakh, dev + heldout, has_near_match)
        validation = []
        validation_summary = None
        if all(validation_files):
            validation, validation_counts = filter_corpus(*validation_files, dev + heldout, has_near_match)
            if not validation:
                raise ValueError("no independent validation pairs remain after FLORES+ screening")
            eligible, exclusions = disjoint_training(eligible, validation, has_near_match)
            validation_summary = {
                "pairs": len(validation), "filter_counts": validation_counts,
                "train_validation_excluded": exclusions,
                "file_sha256": {lang: hashlib.sha256(path.read_bytes()).hexdigest()
                                for lang, path in zip((UZBEK, KAZAKH), validation_files, strict=True)},
            }
        if not eligible:
            raise ValueError("no training pairs remain after filtering")
        random.Random(SEED).shuffle(eligible)
        pairs = eligible[:args.train_count]
        started = datetime.now(timezone.utc).isoformat()
        metrics = train(args, pairs, output, validation)
        evidence = {
            "evidence_status": "genuine", "created_at": started, "source_lang": UZBEK, "target_lang": KAZAKH,
            "dataset_revision": args.dataset_revision, "model_revision": args.model_revision,
            "corpus": args.corpus, "corpus_revision": args.corpus_revision,
            "license_evidence": args.license_evidence, "manifest_sha256": frozen_hash,
            "manifest_commit": frozen_commit, "corpus_file_sha256": {
                lang: hashlib.sha256(path.read_bytes()).hexdigest()
                for lang, path in ((UZBEK, args.uzbek), (KAZAKH, args.kazakh))},
            "filter": "Normalized exact and RapidFuzz ratio on either language against dev and devtest",
            "near_threshold": NEAR_THRESHOLD, "filter_counts": counts, "train_count": len(pairs),
            "seed": SEED, "max_length": 128, "requested_steps": args.steps, "batch_size": args.batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "learning_rate": 2e-4, "precision": "fp16",
            "lora": {"rank": 8, "alpha": 16, "dropout": 0.05, "target_modules": ["q_proj", "v_proj"]},
            **metrics,
        }
        if validation_summary:
            evidence["independent_validation"] = validation_summary
        with (output / "task02-training.json").open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(evidence, indent=2) + "\n")
        print(json.dumps({"filter_counts": counts, "train_count": len(pairs), **metrics}, indent=2))
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
