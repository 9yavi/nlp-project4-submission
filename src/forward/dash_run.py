"""Re-decode just the affected Uzbek inputs and matched raw controls locally."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

from src.dataset.prepare import MANIFEST, ROOT, read_language
from src.forward.score import read_records, check_holdout
from src.reverse.run import MODEL_REVISION, load_translator
from src.translate import MODEL, SOURCE, TARGET, read_frozen_manifest

BATCH = 8
EVIDENCE = ROOT / "results/01-forward/metrics.json"


def normalize(text):
    # Preserve spaces, apostrophes, time separators and minus signs.
    return text.replace("–", "-").replace("—", "-")


def load_baseline(path):
    rows, digest = read_records(path)
    evidence = json.loads(EVIDENCE.read_bytes())["held_out_full"]["nllb"]
    settings = evidence["run_settings"]
    frozen = check_holdout(MANIFEST, rows, settings)
    if digest != evidence["input_sha256"] or frozen != evidence["frozen_manifest_sha256"]:
        raise ValueError("expected the original full M1 baseline and frozen manifest")
    if settings["model_revision"] != MODEL_REVISION or settings["batch_size"] != BATCH:
        raise ValueError("baseline and dash run have different decoding settings")
    return rows, digest


def development(directory, manifest):
    audit = manifest["alignment"]["dev"]
    data = {}
    for lang in (SOURCE, TARGET):
        path = directory / f"{lang}.jsonl"
        if hashlib.sha256(path.read_bytes()).hexdigest() != audit["sha256"][lang]:
            raise ValueError("development export differs from frozen audit")
        data[lang] = read_language(path, "dev", lang, audit["count"])
    if data[SOURCE].keys() != data[TARGET].keys():
        raise ValueError("development languages have different IDs")
    return [{"id": key, "source": text, "reference": data[TARGET][key]}
            for key, text in data[SOURCE].items()]


def affected(rows):
    return [row for row in rows if normalize(row["source"]) != row["source"]]


def unknowns(tokenizer, texts):
    encoded = tokenizer(texts, return_offsets_mapping=True)
    counts = {}
    for text, ids, offsets in zip(texts, encoded.input_ids, encoded.offset_mapping, strict=True):
        for token, (start, end) in zip(ids, offsets, strict=True):
            if token == tokenizer.unk_token_id:
                # Aggregate code points only. Never publish source spans.
                name = " ".join(f"U+{ord(c):04X}" for c in text[start:end])
                counts[name] = counts.get(name, 0) + 1
    return counts


def generate(rows, translate):
    for start in range(0, len(rows), BATCH):
        batch = rows[start:start + BATCH]
        texts = [r["source"] for r in batch]
        raw = translate(texts, SOURCE, TARGET)
        clean = translate([normalize(t) for t in texts], SOURCE, TARGET)
        for row, left, right in zip(batch, raw, clean, strict=True):
            yield {"id": row["id"], "raw": left, "normalized": right}


def run(pairs, dev_dir, output):
    from transformers import AutoTokenizer, __version__ as transformers_version

    if not output.resolve().is_relative_to((ROOT / "runs").resolve()):
        raise ValueError("keep local predictions under runs/")
    baseline, digest = load_baseline(pairs)
    manifest, frozen = read_frozen_manifest(MANIFEST)
    splits = {"dev": development(dev_dir, manifest), "devtest": baseline}
    output.mkdir(parents=True, exist_ok=False)
    tok = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REVISION, src_lang=SOURCE)
    start = perf_counter()
    translate, torch = load_translator(SimpleNamespace(
        model_revision=MODEL_REVISION, device="cpu", adapter=None, partial=None, model_dir=None
    ), SOURCE, TARGET)
    info = {"created_at": datetime.now(timezone.utc).isoformat(),
            "baseline_sha256": digest, "manifest_sha256": frozen, "model_revision": MODEL_REVISION,
            "torch": str(torch), "transformers": transformers_version,
            "model_load_seconds": round(perf_counter() - start, 4), "splits": {}}
    for split, rows in splits.items():
        texts = [r["source"] for r in rows]
        changed = affected(rows)
        stats = {"rows": len(rows), "affected": len(changed),
                 "unknown_before": unknowns(tok, texts),
                 "unknown_after": unknowns(tok, [normalize(t) for t in texts])}
        print(split, stats, flush=True)
        path = output / f"{split}.jsonl"
        start = perf_counter()
        with path.open("x", encoding="utf-8", newline="\n") as handle:
            for i, record in enumerate(generate(changed, translate), 1):
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                if i % BATCH == 0 or i == len(changed):
                    handle.flush()
                    print(f"{split}: {i}/{len(changed)} controls and normalized outputs", flush=True)
        stats["generation_seconds"] = round(perf_counter() - start, 4)
        stats["predictions_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        info["splits"][split] = stats
    (output / "settings.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path)
    parser.add_argument("dev_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.pairs, args.dev_dir, args.output)
