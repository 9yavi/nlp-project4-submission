"""Compare direct and English-pivot NLLB translations on aligned FLORES+ rows."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

SOURCE = "uzn_Latn"
TARGET = "kaz_Cyrl"
PIVOT = "eng_Latn"
DATASET = "openlanguagedata/flores_plus"
MODEL = "facebook/nllb-200-distilled-600M"
BEAMS = 4
MAX_NEW_TOKENS = 128
SEED = 42


def align_rows(source_rows, target_rows):
    references = {str(row["id"]): row["text"] for row in target_rows}
    source_ids = {str(row["id"]) for row in source_rows}
    if (
        len(references) != len(target_rows)
        or len(source_ids) != len(source_rows)
        or source_ids != references.keys()
    ):
        raise ValueError("FLORES+ rows must align by unique source and target IDs.")
    return [
        (str(row["id"]), row["text"], references[str(row["id"])])
        for row in source_rows
    ]


def compare(rows, translate):
    for row_id, source, reference in rows:
        direct = translate(source, SOURCE, TARGET)
        pivot_en = translate(source, SOURCE, PIVOT)
        pivot = translate(pivot_en, PIVOT, TARGET)
        yield {
            "id": row_id,
            "source": source,
            "reference": reference,
            "direct": direct,
            "pivot_en": pivot_en,
            "pivot": pivot,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "devtest"), default="dev")
    parser.add_argument("--limit", type=int, default=10, help="Use 0 for the full split.")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--model-revision", default="main")
    parser.add_argument("--dataset-revision", default="main")
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit must be zero or positive")

    import torch
    from datasets import load_dataset
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, set_seed

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable on this machine")
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("Apple Metal acceleration is unavailable on this machine")

    source_rows = load_dataset(
        DATASET, SOURCE, split=args.split, revision=args.dataset_revision
    )
    target_rows = load_dataset(
        DATASET, TARGET, split=args.split, revision=args.dataset_revision
    )
    rows = align_rows(source_rows, target_rows)
    if args.limit:
        rows = rows[: args.limit]

    set_seed(SEED)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL, revision=args.model_revision
    ).to(args.device).eval()
    tokenizers = {
        language: AutoTokenizer.from_pretrained(
            MODEL, revision=args.model_revision, src_lang=language
        )
        for language in (SOURCE, PIVOT)
    }

    @torch.inference_mode()
    def translate(text, source, target):
        tokenizer = tokenizers[source]
        encoded = tokenizer(text, return_tensors="pt").to(args.device)
        target_id = tokenizer.convert_tokens_to_ids(target)
        if target_id == tokenizer.unk_token_id:
            raise ValueError(f"Unknown NLLB target language: {target}")
        result = model.generate(
            **encoded,
            forced_bos_token_id=target_id,
            num_beams=BEAMS,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
        )
        return tokenizer.decode(result[0], skip_special_tokens=True)

    output = Path("runs") / f"{args.split}-{len(rows)}.jsonl"
    output.parent.mkdir(exist_ok=True)
    temporary = output.with_suffix(".jsonl.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for record in compare(rows, translate):
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    temporary.replace(output)

    output.with_suffix(".settings.json").write_text(
        json.dumps(
            {
                "created_at": datetime.now(timezone.utc).isoformat(),
                "model": MODEL,
                "model_revision": args.model_revision,
                "model_commit": getattr(model.config, "_commit_hash", None),
                "dataset": DATASET,
                "dataset_revision": args.dataset_revision,
                "dataset_fingerprints": {
                    SOURCE: source_rows._fingerprint,
                    TARGET: target_rows._fingerprint,
                },
                "split": args.split,
                "sentence_pairs": len(rows),
                "seed": SEED,
                "num_beams": BEAMS,
                "max_new_tokens": MAX_NEW_TOKENS,
                "device": args.device,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {len(rows)} translation records to {output}")


if __name__ == "__main__":
    main()
