"""Run the ten secondary evaluation cells with checked, resumable batches."""

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from src.dataset.expanded import file_hash
from src.dataset.prepare import KAZAKH, MANIFEST, ROOT, UZBEK, align, read_jsonl, verify_manifest
from src.forward.run_extra import CODES
from src.reverse.hymt import LANGUAGES, PROMPT, REVISION, SCRIPTS, WEIGHTS_SHA256
from src.reverse.hymt import translate as hymt_translate
from src.reverse.run import require_committed_manifest
from src.translate import BEAMS, MAX_NEW_TOKENS, PIVOT, SEED

FLORES = "286d1e920e5ad8cf3a5bbbb5baac111d13d082de"
REVERSE_SHA = "af20a898848dcf6e2295bce646482627ef6a9a18efa46e2ce4e08b4dc428d72a"
DIRECTIONS = {"forward": (UZBEK, KAZAKH), "reverse": (KAZAKH, UZBEK)}
CHECKPOINTS = {
    "m2m100": (("facebook/m2m100_418M", "55c2e61bbf05dfb8d7abccdc3fae6fc8512fd636", "m2m100", "pytorch_model.bin"),),
    "opus": (("Helsinki-NLP/opus-mt-trk-en", "be5007c9e9ab775de82c5d7409ae7d2b330190cc", "opus-trk-en", "pytorch_model.bin"),
             ("Helsinki-NLP/opus-mt-en-trk", "f9d8f6cd9d95d2f8ce34943c1f6cfe610d3bbf92", "opus-en-trk", "pytorch_model.bin")),
    "hymt3": (("tencent/Hy-MT3-1.8B", REVISION, "hymt3-3e6f986", "model.safetensors"),),
}
PINNED_WEIGHT_SHA256 = {
    "facebook/m2m100_418M": "d907ea45e4e4b9db163382a6674f6218b3c59566fe06d77f4055c208b4e87ed1",
    "Helsinki-NLP/opus-mt-trk-en": "28292d5f9bbb61d2eb87cae3d82fa13208a90af4dec3990fd86be9fa0c1f7bee",
    "Helsinki-NLP/opus-mt-en-trk": "8382c39effafc5e3b9f5b0fcdcd10a7efbc551ef57398b6bf175d2e986ecec86",
    "tencent/Hy-MT3-1.8B": WEIGHTS_SHA256,
}


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def read_matrix_inputs(baseline, data_dir, split):
    manifest = json.loads(MANIFEST.read_bytes())
    if manifest["dataset_revision"] != FLORES or file_hash(baseline) != REVERSE_SHA:
        raise ValueError("expected the pinned manifest and original reverse NLLB baseline")
    require_committed_manifest(MANIFEST)
    rows, audit = align(data_dir, split)
    if split == "dev":
        return rows[:10]
    verify_manifest(MANIFEST, rows, audit, FLORES)
    if [(r["id"], r["reference"], r["source"]) for r in read_jsonl(baseline)] != rows:
        raise ValueError("baseline IDs or references differ from the authorized FLORES+ exports")
    return rows


def validate_records(records, expected, pivot, *, complete=True):
    if len(records) > len(expected) or (complete and len(records) != len(expected)):
        raise ValueError("incorrect prediction count")
    for index, (row, pair) in enumerate(zip(records, expected), 1):
        if not isinstance(row, dict) or tuple(row.get(key) for key in ("id", "source", "reference")) != pair:
            raise ValueError(f"ordered ID or source/reference mismatch at row {index}")
        if row.get("error") or row.get("failed"):
            raise ValueError(f"unresolved generation at row {index}")
        if not isinstance(row.get("translation"), str) or (pivot and not isinstance(row.get("pivot_en"), str)):
            raise ValueError(f"missing or invalid translated field at row {index}")


def load_batches(directory, expected, pivot, configuration):
    records, evidence = [], []
    for path in sorted(directory.glob("*.json")):
        batch = json.loads(path.read_bytes())
        rows, info = batch["records"], batch["evidence"]
        offset = len(records)
        if (path.name != f"{offset:06d}.json" or not rows or info["start"] != offset
                or info["count"] != len(rows) or batch["configuration_sha256"] != configuration
                or digest(rows) != batch["records_sha256"]):
            raise ValueError(f"invalid batch provenance for {path.name}")
        validate_records(rows, expected[offset:offset + len(rows)], pivot)
        records.extend(rows)
        evidence.append(info)
    return records, evidence


def atomic_write(path, payload):
    scratch = path.with_name(path.name + ".tmp")
    with scratch.open("wb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    scratch.replace(path)


def load_family(family, root):
    import torch
    from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer, set_seed

    set_seed(SEED)
    models, provenance = [], {}
    for repo, revision, folder, filename in CHECKPOINTS[family]:
        path = root / folder
        weight_hash = file_hash(path / filename)
        if weight_hash != PINNED_WEIGHT_SHA256[repo]:
            raise ValueError(f"{repo} weights differ from the pinned snapshot")
        provenance[repo] = {"revision": revision, "weights_sha256": weight_hash,
                            "configuration_sha256": {file.name: file_hash(file) for file in sorted(path.iterdir())
                                                     if file.is_file() and file.suffix in (".json", ".jinja", ".model", ".spm")}}
        if family == "hymt3":
            tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, padding_side="left")
            if tokenizer.pad_token_id is None:
                tokenizer.pad_token = tokenizer.eos_token
            model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, dtype=torch.bfloat16,
                                                       attn_implementation="sdpa")
        else:
            tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
            model = AutoModelForSeq2SeqLM.from_pretrained(path, local_files_only=True)
        models.append((tokenizer, model.to("cuda").eval()))

    def generate(texts, direction, hop):
        source, target = DIRECTIONS[direction]
        if family == "hymt3":
            tokenizer, model = models[0]
            tags = {"direct": (source, target), "first": (source, PIVOT), "second": (PIVOT, target)}[hop]
            return hymt_translate(model, tokenizer, texts, *tags, len(texts))
        tokenizer, model = models[int(family == "opus" and hop == "second")]
        source_code, target_code, script = CODES[direction]
        controls = {}
        if family == "m2m100":
            src, tgt = {"direct": (source_code, target_code), "first": (source_code, "en"),
                        "second": ("en", target_code)}[hop]
            tokenizer.src_lang = src
            controls["forced_bos_token_id"] = tokenizer.get_lang_id(tgt)
        if family == "opus" and hop == "second":
            prefix = f">>{script}<<"
            if prefix not in tokenizer.supported_language_codes:
                raise ValueError(f"OPUS tokenizer is missing {prefix}")
            texts = [f"{prefix} {text}" for text in texts]
        inputs = tokenizer(texts, padding=True, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            output = model.generate(**inputs, **controls, num_beams=BEAMS, max_new_tokens=MAX_NEW_TOKENS,
                                    do_sample=False)
        return tokenizer.batch_decode(output, skip_special_tokens=True)

    return generate, provenance


def generate_batch(generate, rows, direction, pivot):
    sources = [item[1] for item in rows]
    if pivot:
        intermediate = generate(sources, direction, "first")
        viable = [text for text in intermediate if text.strip()]
        translated = iter(generate(viable, direction, "second") if viable else [])
        hypotheses = [next(translated) if text.strip() else "" for text in intermediate]
        records = [dict(id=i, source=s, reference=r, translation=h, pivot_en=e)
                   for (i, s, r), h, e in zip(rows, hypotheses, intermediate, strict=True)]
    else:
        records = [dict(id=i, source=s, reference=r, translation=h)
                   for (i, s, r), h in zip(rows, generate(sources, direction, "direct"), strict=True)]
    validate_records(records, rows, pivot)
    return records


def run_cell(generate, rows, output, settings, load_seconds, execution_limit=None):
    import torch

    pivot = settings["route"] == "pivot"
    batches = output.with_suffix(".batches")
    batches.mkdir(parents=True, exist_ok=True)
    configuration = digest(settings)
    records, evidence = load_batches(batches, rows, pivot, configuration)
    sidecar = output.with_suffix(".settings.json")
    if output.exists() and sidecar.exists():
        saved = json.loads(sidecar.read_bytes())
        if (saved["configuration_sha256"] != configuration or saved["output_sha256"] != file_hash(output)
                or list(read_jsonl(output)) != records):
            raise ValueError(f"existing output differs from verified batches for {output.name}")
        validate_records(records, rows, pivot)
        return
    size = evidence[-1]["batch_size"] if evidence else settings["requested_batch_size"]
    adjustment = None
    if execution_limit and size > execution_limit:
        adjustment = {"reason": "limit CUDA memory and host paging", "from": size, "to": execution_limit}
        size = execution_limit
    torch.cuda.empty_cache()
    while len(records) < len(rows):
        start = len(records)
        retries = []
        began = perf_counter()
        torch.cuda.reset_peak_memory_stats()
        while True:
            try:
                new_rows = generate_batch(generate, rows[start:start + size], settings["direction"], pivot)
                break
            except torch.cuda.OutOfMemoryError:
                if size == 1:
                    raise
                retries.append({"reason": "CUDA out of memory", "batch_size": size})
                size = max(1, size // 2)
                torch.cuda.empty_cache()
        info = {"start": start, "count": len(new_rows), "batch_size": size,
                "generation_seconds": round(perf_counter() - began, 6),
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                "retries": retries, "completed_at": datetime.now(timezone.utc).isoformat()}
        if adjustment:
            info["execution_adjustment"] = adjustment
            adjustment = None
        envelope = {"configuration_sha256": configuration, "records_sha256": digest(new_rows),
                    "records": new_rows, "evidence": info}
        atomic_write(batches / f"{start:06d}.json", canonical(envelope))
        records.extend(new_rows)
        evidence.append(info)
        print(f"{settings['split']} {settings['direction']}/{output.stem}: {len(records)}/{len(rows)}", flush=True)
    validate_records(records, rows, pivot)
    payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records).encode("utf-8")
    if output.exists() and output.read_bytes() != payload:
        raise ValueError(f"existing output differs from verified batches for {output.name}")
    atomic_write(output, payload)
    summary = {**settings, "configuration_sha256": configuration, "output_sha256": file_hash(output),
               "model_load_seconds_this_session": round(load_seconds, 6), "rows": len(records),
               "generation_seconds": round(sum(batch["generation_seconds"] for batch in evidence), 6),
               "peak_allocated_bytes": max(batch["peak_allocated_bytes"] for batch in evidence),
               "peak_reserved_bytes": max(batch["peak_reserved_bytes"] for batch in evidence),
               "batch_evidence": evidence}
    atomic_write(sidecar, json.dumps(summary, indent=2, ensure_ascii=False).encode("utf-8") + b"\n")


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=CHECKPOINTS, required=True)
    parser.add_argument("--baseline", type=Path, default=Path("runs/reverse/nllb-devtest-1012.jsonl"))
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--models-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--execution-batch-limit", type=int, help="Lower execution batch size without changing resume identity")
    args = parser.parse_args()
    if args.batch_size < 1 or not torch.cuda.is_available():
        parser.error("positive batch size and CUDA required")
    if args.execution_batch_limit is not None and not 1 <= args.execution_batch_limit <= args.batch_size:
        parser.error("execution batch limit must be between 1 and --batch-size")
    dev = read_matrix_inputs(args.baseline, args.data_dir, "dev")
    frozen = read_matrix_inputs(args.baseline, args.data_dir, "devtest")
    began = perf_counter()
    generate, models = load_family(args.family, args.models_dir)
    loading = perf_counter() - began
    hy = args.family == "hymt3"
    settings = {"system": args.family, "models": models, "dataset_revision": FLORES,
                "manifest_sha256": file_hash(MANIFEST), "source_baseline_sha256": REVERSE_SHA,
                "dtype": "bfloat16" if hy else "float32", "device": torch.cuda.get_device_name(),
                "seed": SEED, "num_beams": 1 if hy else BEAMS, "max_new_tokens": MAX_NEW_TOKENS,
                "do_sample": False, "requested_batch_size": args.batch_size,
                "software": {name: version(name) for name in ("torch", "transformers", "sacrebleu")}}
    if hy:
        settings.update({"prompt": PROMPT, "language_names": LANGUAGES, "target_scripts": SCRIPTS,
                         "repetition_penalty": 1.05, "padding_side": "left"})
    for split, original, directory in (("dev", dev, "full-matrix-dev"), ("devtest", frozen, "full-matrix")):
        for direction, tags in DIRECTIONS.items():
            rows = original if direction == "forward" else [(i, t, s) for i, s, t in original]
            local = ROOT / "runs" / directory / direction
            controls = {}
            if args.family == "m2m100":
                controls = {"source_code": CODES[direction][0], "target_code": CODES[direction][1],
                            "pivot_code": "en"}
            elif args.family == "opus":
                controls = {"second_hop_prefix": f">>{CODES[direction][2]}<<"}
            for route in (("pivot",) if args.family == "opus" else ("direct", "pivot")):
                run_cell(generate, rows, local / f"{args.family}-{route}.jsonl",
                         {**settings, **controls, "split": split, "input_sha256": digest(rows), "route": route,
                          "direction": direction, "source_lang": tags[0], "target_lang": tags[1]}, loading,
                         args.execution_batch_limit)


if __name__ == "__main__":
    main()
