"""Evaluate dash preprocessing and reference-free routing on verified M1 outputs."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from src.dataset.prepare import MANIFEST, ROOT, read_jsonl
from src.forward.dash_run import EVIDENCE, affected, development, load_baseline
from src.forward.number_guard import CLOCK, DASH_RANGE, DIGITS, choose, digits, matches
from src.reverse.compare_adapter import paired_intervals
from src.reverse.run import MODEL_REVISION, score
from src.translate import read_frozen_manifest


def join(rows, predictions):
    expected = [r["id"] for r in affected(rows)]
    if expected != [p["id"] for p in predictions]:
        raise ValueError("missing, duplicate or misordered dash controls")
    if not all(isinstance(p[k], str) for p in predictions for k in ("raw", "normalized")):
        raise ValueError("invalid translation in dash controls")
    by_id = {p["id"]: p for p in predictions}
    return [dict(r, **by_id[r["id"]]) if r["id"] in by_id else r.copy() for r in rows]


def decide(row):
    source, direct = row["source"], row["direct"]
    clean = row.get("normalized", direct)
    selected, action = choose(source, direct, clean, row["pivot_en"], row["pivot"])
    # Keep the simpler surface-only rule as a diagnostic ablation.
    numbers = digits(source)
    naive = clean
    if numbers and numbers != digits(clean) and numbers == digits(row["pivot"]):
        naive = row["pivot"]
    return dict(row, normalized=clean, naive=naive, guarded=selected, action=action)


def diagnostic(rows, names):
    numbered = [r for r in rows if digits(r["source"])]
    no_numbers = [r for r in rows if not digits(r["source"])]
    ranges = [r for r in numbered if DASH_RANGE.search(r["source"])]
    times = [r for r in numbered if CLOCK.search(r["source"])]

    def mismatches(group, key):
        return sum(digits(r["source"]) != digits(r[key]) for r in group)

    return {
        "rows": len(rows), "numbered": len(numbered), "no_digits": len(no_numbers),
        "dash_between_digits": len(ranges), "clock_rows": len(times),
        "by_output": {
            name: {
                "digit_mismatches": mismatches(numbered, name),
                "dash_row_mismatches": mismatches(ranges, name),
                "digits_added_to_unmarked_sources": mismatches(no_numbers, name),
                "clock_rows_failing_guard": sum(not matches(r["source"], r[name]) for r in times),
                "numbered_rows_failing_guard": sum(not matches(r["source"], r[name]) for r in numbered),
            } for name in names
        },
    }


def summary(rows, names):
    result = score(rows, {key: key for key in names})
    result["diagnostic"] = diagnostic(rows, [*names, "reference"])
    result["prediction_sha256"] = {
        key: hashlib.sha256(json.dumps([[r["id"], r[key]] for r in rows],
                                      ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
        for key in names
    }
    return result


def evaluate(pairs, dev_dir, directory):
    original, digest = load_baseline(pairs)
    manifest, frozen = read_frozen_manifest(MANIFEST)
    info = json.loads((directory / "settings.json").read_bytes())
    if (info["baseline_sha256"], info["manifest_sha256"], info["model_revision"]) != (
        digest, frozen, MODEL_REVISION
    ):
        raise ValueError("dash run and baseline provenance differ")

    def controls(split, records):
        path = directory / f"{split}.jsonl"
        evidence = info["splits"][split]
        if hashlib.sha256(path.read_bytes()).hexdigest() != evidence["predictions_sha256"]:
            raise ValueError("dash predictions changed after generation")
        measured = list(read_jsonl(path))
        if (len(records), len(measured)) != (evidence["rows"], evidence["affected"]):
            raise ValueError("dash run counts differ")
        return join(records, measured)

    dev = affected(controls("dev", development(dev_dir, manifest)))
    full = [decide(row) for row in controls("devtest", original)]
    subset = affected(full)
    comparison = summary(full, ["direct", "pivot", "normalized", "naive", "guarded"])
    expected = json.loads(EVIDENCE.read_bytes())["held_out_full"]["nllb"]
    if (comparison["metric_signatures"] != expected["metric_signatures"] or
            any(comparison["routes"][k][m] != expected["routes"][k][m]
                for k in ("direct", "pivot") for m in ("bleu", "chrf", "empty_outputs"))):
        raise ValueError("M1 baseline scores or signatures could not be reproduced")
    comparison["actions"] = dict(Counter(r["action"] for r in full))
    comparison["control_differences"] = sum(r["direct"] != r["raw"] for r in subset)
    comparison["normalized_text_changes"] = sum(r["direct"] != r["normalized"] for r in full)
    comparison["naive_pivot_switches"] = sum(r["normalized"] != r["naive"] for r in full)
    changed = [r for r in full if r["direct"] != r["guarded"]]
    comparison["guarded_changes"] = {
        "rows": len(changed),
        "ordered_digits_also_match_reference": sum(
            DIGITS.findall(r["guarded"]) == DIGITS.findall(r["reference"]) for r in changed
        ),
    }
    comparison["mismatch_transitions"] = {}
    for key in ("normalized", "naive", "guarded"):
        transitions = Counter()
        for r in full:
            source = digits(r["source"])
            if source:
                before = "match" if source == digits(r["direct"]) else "mismatch"
                after = "match" if source == digits(r[key]) else "mismatch"
                transitions[f"{before}_to_{after}"] += 1
        comparison["mismatch_transitions"][key] = dict(transitions)

    def as_run(name):
        return [{"translation": r[name], "reference": r["reference"]} for r in full]

    comparison["guarded_minus_direct"] = {
        "delta": {m: round(comparison["routes"]["guarded"][m] - comparison["routes"]["direct"][m], 6)
                  for m in ("bleu", "chrf")},
        "intervals": paired_intervals(as_run("direct"), as_run("guarded"), 2000),
    }
    report = {
        "scope": "Exploratory forward reanalysis after seeing baseline devtest outputs",
        "execution": info,
        "dataset_revision": manifest["dataset_revision"],
        "decoding": {k: expected["run_settings"][k] for k in
                     ("model", "source_lang", "target_lang", "seed", "num_beams", "max_new_tokens",
                      "do_sample", "device", "precision", "batch_size")},
        "dev_affected_only": summary(dev, ["raw", "normalized"]),
        "devtest_affected_only": summary(subset, ["raw", "normalized"]),
        "devtest_full": comparison,
    }
    return report, full


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path)
    parser.add_argument("dev_dir", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--local-output", type=Path, help="New private JSONL under runs/")
    args = parser.parse_args()
    if args.local_output and not args.local_output.resolve().is_relative_to((ROOT / "runs").resolve()):
        parser.error("write predictions only under runs/")
    report, rows = evaluate(args.pairs, args.dev_dir, args.directory)
    if args.local_output:
        with args.local_output.open("x", encoding="utf-8") as file:
            for row in rows:
                item = {"id": row["id"], "translation": row["guarded"], "action": row["action"]}
                file.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
