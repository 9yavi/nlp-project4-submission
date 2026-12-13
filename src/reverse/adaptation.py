"""Run a matched single-pass NLLB adaptation in one or both directions."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

from src.dataset.expanded import WIKIMEDIA_SHA256, file_hash
from src.dataset.prepare import KAZAKH, MANIFEST, ROOT, UZBEK
from src.reverse.partial import (WEIGHTS, freeze_except_final_decoder, load_partial_weights, parameter_digest,
                                 save_partial_weights)
from src.reverse.run import MODEL_REVISION, MODEL_SHA256, require_committed_manifest, verify_local_checkpoint
from src.translate import SEED


PRIOR_RUN = ROOT / "results/02-reverse/expanded-training.json"
MATCHED_FORWARD_RUN = ROOT / "results/02-reverse/adaptation-comparison.json"
TRAIN_COUNT = 13_485
VALIDATION_COUNT = 250
EFFECTIVE_BATCH = 20
MAX_LENGTH = 128
LORA = {"r": 8, "lora_alpha": 16, "lora_dropout": 0.05, "target_modules": ["q_proj", "v_proj"]}
LEARNING_RATES = {"lora": 2e-4, "partial": 1e-5}
DIRECTION_TAGS = {"forward": (UZBEK, KAZAKH), "reverse": (KAZAKH, UZBEK)}


def chunks(items, size):
    for start in range(0, len(items), size):
        yield items[start:start + size]


def ordered_id_hash(ids):
    return hashlib.sha256("".join(f"{identifier}\n" for identifier in ids).encode("ascii")).hexdigest()


def directed_id_hash(examples):
    return hashlib.sha256("".join(f"{identifier}\t{direction}\n" for identifier, direction in examples
                                  ).encode("ascii")).hexdigest()


def run_directions(mode):
    return ("forward", "reverse") if mode == "shared" else (mode,)


def tagged_pairs(pairs, direction):
    if direction == "reverse":
        return [(kk, uz) for uz, kk in pairs]
    return pairs


def merge_directed_examples(alignment_ids, by_direction):
    """Interleave forward then reverse for each pair, using its frozen alignment ID."""
    directions = tuple(by_direction)
    return [((identifier, direction), example)
            for identifier, *features in zip(alignment_ids, *by_direction.values(), strict=True)
            for direction, example in zip(directions, features, strict=True)]


def verify_forward_split(audit):
    previous = json.loads(MATCHED_FORWARD_RUN.read_bytes())["preparation"]
    if audit["split_sha256"] != previous["split_sha256"]:
        raise ValueError("the six split files must match the earlier 13,485-pair forward comparison")
    if any(audit[key] != previous[key] for key in
           ("manifest_sha256", "flores_revision", "train_count", "validation_count")):
        raise ValueError("the split audit disagrees with the earlier 13,485-pair forward comparison")


def load_splits(directory):
    audit = json.loads((directory / "split-audit.json").read_bytes())
    old = json.loads(PRIOR_RUN.read_bytes())["preparation"]
    manifest_sha256 = file_hash(MANIFEST)
    manifest_commit = require_committed_manifest(MANIFEST)
    if any(audit[key] != value for key, value in (
        ("train_count", TRAIN_COUNT), ("validation_count", VALIDATION_COUNT),
        ("eligible_train_after_validation", TRAIN_COUNT), ("seed", SEED),
        ("flores_revision", old["flores_revision"]), ("manifest_sha256", manifest_sha256),
        ("manifest_commit", manifest_commit),
    )):
        raise ValueError("split audit differs from the approved counts, seed or frozen FLORES+ metadata")
    if audit["training_source"]["sha256"] != WIKIMEDIA_SHA256:
        raise ValueError("the training split must come from the pinned OPUS Wikimedia archive")
    split_hashes = audit["split_sha256"]
    train, validation = [], []
    split_ids = []
    for name, size, pairs in (("train", TRAIN_COUNT, train), ("validation", VALIDATION_COUNT, validation)):
        filenames = [f"{name}.{language}.txt" for language in ("uz", "kk", "opus-lines")]
        for filename in filenames:
            if file_hash(directory / filename) != split_hashes[filename]:
                raise ValueError(f"{filename} differs from its prepared hash")
            if name == "validation" and split_hashes[filename] != old["split_sha256"][filename]:
                raise ValueError(f"{filename} differs from the original 5,000-pair run's validation split")
        uz, kk, raw_ids = [(directory / filename).read_text(encoding="utf-8").splitlines() for filename in filenames]
        ids = [int(value) for value in raw_ids]
        if len(uz) != size or len(kk) != size or len(ids) != size or len(set(ids)) != size:
            raise ValueError(f"{name} must contain {size} unique aligned records")
        if not all(text.strip() for text in uz + kk):
            raise ValueError(f"{name} contains empty text")
        pairs.extend(zip(uz, kk, strict=True))
        split_ids.append(ids)
    train_ids, validation_ids = split_ids
    if set(train_ids).intersection(validation_ids):
        raise ValueError("OPUS alignment IDs overlap across train and validation")
    old_count = old["train_count"]
    prefix_hash = ordered_id_hash(train_ids[:old_count])
    if prefix_hash != old["split_sha256"]["train.opus-lines.txt"]:
        raise ValueError("the first 5,000 alignment IDs do not match the earlier LoRA run")
    audit["previous_train_prefix_count"] = old_count
    audit["previous_train_prefix_sha256"] = prefix_hash
    return train, validation, train_ids, audit


def encode_pairs(tokenizer, pairs, source_lang=UZBEK, target_lang=KAZAKH):
    features = []
    source_tag = tokenizer.convert_tokens_to_ids(source_lang)
    target_tag = tokenizer.convert_tokens_to_ids(target_lang)
    if tokenizer.unk_token_id in (source_tag, target_tag):
        raise ValueError("NLLB tokenizer lacks an expected language tag")
    for group in chunks(pairs, 128):
        uz, kk = zip(*group, strict=True)
        encoded = tokenizer(list(uz), text_target=list(kk), max_length=MAX_LENGTH, truncation=True)
        for input_ids, attention_mask, labels in zip(encoded["input_ids"], encoded["attention_mask"],
                                                     encoded["labels"], strict=True):
            if source_tag not in input_ids or target_tag not in labels:
                raise ValueError("an example lost a source or target language tag")
            features.append({"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels})
    return features


def loss_for(model, collate, features):
    import torch

    batch = {key: value.to("cuda") for key, value in collate(features).items()}
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        return model(**batch, use_cache=False).loss


def validation_loss(model, collate, validation, microbatch):
    import torch

    model.eval()
    weighted_loss, count = 0.0, 0
    with torch.inference_mode():
        for batch in chunks(validation, microbatch):
            tokens = sum(len(item["labels"]) for item in batch)
            weighted_loss += loss_for(model, collate, batch).item() * tokens
            count += tokens
    return weighted_loss / count


def probe_predictions(model, tokenizer, features, target_lang=KAZAKH):
    import torch

    model.eval()
    inputs = [{"input_ids": item["input_ids"], "attention_mask": item["attention_mask"]} for item in features[:2]]
    batch = tokenizer.pad(inputs, return_tensors="pt").to("cuda")
    with torch.inference_mode():
        ids = model.generate(**batch, do_sample=False, num_beams=1, max_new_tokens=24, use_cache=True,
                             forced_bos_token_id=tokenizer.convert_tokens_to_ids(target_lang))
    return hashlib.sha256(json.dumps(ids.cpu().tolist()).encode("ascii")).hexdigest()


def validation_by_direction(model, collate, split, microbatch):
    losses = {direction: validation_loss(model, collate, items, microbatch) for direction, items in split.items()}
    if not all(math.isfinite(value) for value in losses.values()):
        raise ValueError("validation loss is nonfinite")
    return sum(losses.values()) / len(losses), losses


def check_probes(model, tokenizers, split):
    return {direction: probe_predictions(model, tokenizers[direction], items, DIRECTION_TAGS[direction][1])
            for direction, items in split.items()}


def train(args, train_pairs, validation_pairs, train_ids, audit):
    import torch
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq,
                              get_linear_schedule_with_warmup, set_seed)

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise ValueError("the matched BF16 experiment requires a CUDA GPU with BF16 support")
    started = perf_counter()
    set_seed(SEED)
    verify_local_checkpoint(args.model_dir, MODEL_REVISION)
    directions = run_directions(args.direction)
    tags = {direction: DIRECTION_TAGS[direction] for direction in directions}
    tokenizers = {direction: AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True,
                                                          src_lang=source, tgt_lang=target)
                  for direction, (source, target) in tags.items()}
    train_sets = {direction: encode_pairs(tokenizers[direction], tagged_pairs(train_pairs, direction), *tags[direction])
                  for direction in directions}
    validation = {direction: encode_pairs(tokenizers[direction], tagged_pairs(validation_pairs, direction),
                                          *tags[direction]) for direction in directions}
    examples = merge_directed_examples(train_ids, train_sets)
    expected_order = [(identifier, direction) for identifier in train_ids for direction in directions]
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model_dir, local_files_only=True)
    if args.method == "lora":
        model = get_peft_model(model, LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM, **LORA))
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        freeze_except_final_decoder(model)
    frozen = {name: parameter for name, parameter in model.named_parameters() if not parameter.requires_grad}
    updating = {name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad}
    frozen_before = parameter_digest(frozen)
    partial_before = parameter_digest(updating) if args.method == "partial" else None
    model.to("cuda")
    collate = DataCollatorForSeq2Seq(tokenizers[directions[0]], model=model)
    learning_rate = LEARNING_RATES[args.method]
    optimizer = torch.optim.AdamW(updating.values(), lr=learning_rate, weight_decay=0)
    total_steps = math.ceil(len(examples) / EFFECTIVE_BATCH)
    schedule = get_linear_schedule_with_warmup(optimizer, 0, total_steps)
    args.output.mkdir(parents=True)
    setup_seconds = perf_counter() - started
    started = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    loss_sum, label_count, seen, history = 0.0, 0, [], []
    best_loss, best_step, best_hash = math.inf, None, None
    for step, group in enumerate(chunks(examples, EFFECTIVE_BATCH), 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        group_tokens = sum(len(example["labels"]) for _, example in group)
        step_loss = torch.zeros((), device="cuda")
        for micro in chunks(group, args.microbatch):
            identifiers, examples_in_batch = zip(*micro, strict=True)
            tokens = sum(len(example["labels"]) for example in examples_in_batch)
            loss = loss_for(model, collate, examples_in_batch)
            (loss * (tokens / group_tokens)).backward()
            step_loss += loss.detach() * tokens
            seen.extend(identifiers)
        torch.nn.utils.clip_grad_norm_(updating.values(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        loss_sum += step_loss.item()
        label_count += group_tokens
        if step == 1 or step % 25 == 0:
            print(json.dumps({"method": args.method, "step": step, "of": total_steps,
                              "examples_seen": len(seen), "elapsed_seconds": round(perf_counter() - started, 1)}),
                  flush=True)
        if step % args.eval_steps == 0 or step == total_steps:
            val_loss, directional_losses = validation_by_direction(model, collate, validation, args.microbatch)
            history.append({"step": step, "loss": val_loss, "direction_losses": directional_losses})
            print(json.dumps({"method": args.method, "step": step, "validation_loss": val_loss,
                              "direction_losses": directional_losses}), flush=True)
            if val_loss < best_loss:
                best_loss, best_step = val_loss, step
                checkpoint = args.output / f"checkpoint-{step}"
                checkpoint.mkdir()
                if args.method == "lora":
                    model.save_pretrained(checkpoint)
                else:
                    save_partial_weights(model, checkpoint)
                best_hash = check_probes(model, tokenizers, validation)
    torch.cuda.synchronize()
    runtime = perf_counter() - started
    peaks = {"allocated_bytes": torch.cuda.max_memory_allocated(), "reserved_bytes": torch.cuda.max_memory_reserved()}
    if seen != expected_order or step != total_steps:
        raise ValueError("the run did not visit exactly one full ordered training pass")
    # Clear optimizer state and restore the original frozen weights for a cold reload check.
    optimizer.zero_grad(set_to_none=True)
    frozen_after = parameter_digest(frozen)
    if frozen_after != frozen_before:
        raise ValueError("a frozen model parameter changed")
    selected = args.output / f"checkpoint-{best_step}"
    weights = selected / ("adapter_model.safetensors" if args.method == "lora" else WEIGHTS)
    trainable = {"names": sorted(updating), "count": sum(parameter.numel() for parameter in updating.values())}
    if args.method == "partial":
        partial_after = parameter_digest(updating)
        if partial_after == partial_before:
            raise ValueError("partial fine-tuning did not update the final decoder blocks")
        trainable.update({"sha256_before": partial_before, "sha256_after_last_update": partial_after})
    last_update_examples = len(group)
    del model, frozen, updating, optimizer, schedule, collate, loss, step_loss
    torch.cuda.empty_cache()
    baseline = AutoModelForSeq2SeqLM.from_pretrained(args.model_dir, local_files_only=True)
    if args.method == "lora":
        reloaded = PeftModel.from_pretrained(baseline, selected, local_files_only=True)
    else:
        reloaded = load_partial_weights(baseline, selected)
    if check_probes(reloaded.to("cuda"), tokenizers, validation) != best_hash:
        raise ValueError("the cold-loaded checkpoint changed the validation probe predictions")
    coverage = {direction: [identifier for identifier, observed in seen if observed == direction]
                for direction in directions}
    counts = {direction: {"source_lang": tags[direction][0], "target_lang": tags[direction][1],
                          "train_examples": len(coverage[direction]), "validation_examples": len(validation[direction]),
                          "ordered_alignment_ids_sha256": ordered_id_hash(coverage[direction])}
              for direction in directions}
    source_lang, target_lang = tags[directions[0]] if len(directions) == 1 else (None, None)
    return selected, {
        "evidence_status": "genuine", "method": args.method, "model_revision": MODEL_REVISION,
        "base_weights_sha256": MODEL_SHA256, "dataset_revision": audit["flores_revision"],
        "manifest_sha256": audit["manifest_sha256"], "manifest_commit": audit["manifest_commit"],
        "split_sha256": audit["split_sha256"], "source_lang": source_lang, "target_lang": target_lang, "seed": SEED,
        "training_direction": args.direction, "direction_coverage": counts,
        "examples_seen": len(seen), "ordered_examples_sha256": (
            ordered_id_hash(coverage[directions[0]]) if len(directions) == 1 else directed_id_hash(seen)),
        "ordered_directed_examples_sha256": directed_id_hash(seen),
        "optimizer_steps": step, "last_update_examples": last_update_examples, "epochs": 1,
        "effective_batch_size": EFFECTIVE_BATCH, "microbatch_size": args.microbatch, "max_tokens": MAX_LENGTH,
        "learning_rate": learning_rate, "optimizer": "AdamW, zero weight decay, linear decay, no warmup",
        "train_loss_token_mean": loss_sum / label_count, "precision": "BF16 autocast with FP32 parameter storage",
        "gpu": torch.cuda.get_device_name(), "peak_gpu_memory": peaks, "torch_version": torch.__version__,
        "setup_seconds": round(setup_seconds, 4), "training_and_validation_seconds": round(runtime, 4),
        "examples_per_second": round(len(seen) / runtime, 4),
        "trainable": trainable, "lora_settings": LORA if args.method == "lora" else None,
        "frozen_parameter_sha256_before": frozen_before, "frozen_parameter_sha256_after": frozen_after,
        "checkpoint_selection": {"metric": (
            "equal-weight mean of direction-specific token-mean validation losses" if len(directions) == 2
            else "validation token-mean loss"), "step": best_step, "loss": best_loss,
                                 "history": history, "weights_sha256": file_hash(weights),
                                 "cold_reload_probe_sha256": (
                                     best_hash[directions[0]] if len(directions) == 1 else directed_id_hash(
                                         [(digest, direction) for direction, digest in best_hash.items()])),
                                 "cold_reload_probe_by_direction_sha256": best_hash},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", required=True, type=Path)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--method", required=True, choices=LEARNING_RATES)
    parser.add_argument("--direction", choices=("forward", "reverse", "shared"), default="forward")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--microbatch", type=int, default=4)
    parser.add_argument("--eval-steps", type=int)
    parser.add_argument("--verify-splits", action="store_true", help="Verify split evidence and return before training")
    args = parser.parse_args()
    try:
        if args.eval_steps is None:
            args.eval_steps = 270 if args.direction == "shared" else 135
        if args.direction != "forward" and args.method != "lora":
            raise ValueError("reverse and shared training use LoRA")
        train_pairs, validation, train_ids, audit = load_splits(args.splits)
        if args.direction != "forward":
            verify_forward_split(audit)
        if args.verify_splits:
            print(json.dumps(audit, indent=2))
            return
        if args.microbatch <= 0 or EFFECTIVE_BATCH % args.microbatch or args.eval_steps <= 0:
            raise ValueError("microbatch must be a positive divisor of 20 and eval steps must be positive")
        if args.output.exists() or not args.output.resolve().is_relative_to(ROOT / "checkpoints"):
            raise ValueError("choose a new output directory under the ignored checkpoints/ directory")
        checkpoint, evidence = train(args, train_pairs, validation, train_ids, audit)
        payload = json.dumps(evidence, indent=2) + "\n"
        (checkpoint / "task02-training.json").write_text(payload, encoding="utf-8")
        (args.output / "selected.json").write_text(json.dumps({"checkpoint": checkpoint.name}) + "\n", encoding="utf-8")
        print(json.dumps({"method": args.method, "selected": checkpoint.name, "steps": evidence["optimizer_steps"],
                          "examples_seen": evidence["examples_seen"], "validation_loss": evidence["checkpoint_selection"]["loss"]}))
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
