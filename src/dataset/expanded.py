"""Audit the Sanatbek candidate and prepare licensed OPUS Wikimedia training splits."""

import argparse
import ast
import csv
import hashlib
import io
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from itertools import zip_longest
from pathlib import Path
from zipfile import ZipFile

from src.dataset.prepare import MANIFEST, ROOT, align, normalize, verify_manifest
from src.reverse.adapter import NEAR_THRESHOLD, disjoint_training, has_near_match, screen_pairs
from src.reverse.run import require_committed_manifest
from src.translate import SEED

CANDIDATE_REVISION = "d13f750950ca7a5cf0f2931a6e315b0ea3fc30e3"
CANDIDATE_SHA256 = "66c7d2ca0071392b1a18d6a4560512f39a204f33da1088dbacc8cce4bde4ccec"
WIKIMEDIA_RELEASE = "v20260327"
WIKIMEDIA_SHA256 = "eedf60fbced9310d609af1841ddf5dca28b1bbfc179afd2fec7dad0d8c1c40fc"
WIKIMEDIA_REVISION = "70dde5b23d3db13bfff83686237811cd3d901c80"  # Archive SHA-1 for trainer CLI.
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def audit_candidate(path, benchmark, licensed_pairs):
    counts, seen = Counter(), set()
    uz_refs, kk_refs = [{normalize(row[column]) for row in benchmark} for column in (1, 2)]
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row_number, row in enumerate(csv.DictReader(stream), 2):
            counts["input"] += 1
            try:
                translation = ast.literal_eval(row["translation"])
                uz, kk = translation["uz"], translation["kz"]
                if not isinstance(uz, str) or not isinstance(kk, str):
                    raise ValueError("expected text on both sides")
            except (KeyError, SyntaxError, TypeError, ValueError) as error:
                raise ValueError(f"invalid translation on candidate CSV row {row_number}") from error
            pair = normalize(uz), normalize(kk)
            if not all(pair):
                counts["empty"] += 1
                continue
            if pair in seen:
                counts["normalized_duplicates"] += 1
            seen.add(pair)
            counts["benchmark_exact"] += pair[0] in uz_refs or pair[1] in kk_refs
            counts["licensed_wikimedia_pair_matches"] += pair in licensed_pairs
    counts["unique_nonempty"] = len(seen)
    return {key: counts[key] for key in ("input", "empty", "normalized_duplicates", "unique_nonempty",
                                        "benchmark_exact", "licensed_wikimedia_pair_matches")}


def mostly_script(text, script):
    letters = [unicodedata.name(char, "") for char in text if unicodedata.category(char).startswith("L")
               and unicodedata.category(char) != "Lm"]
    return bool(letters) and 10 * sum(name.startswith(script) for name in letters) >= 9 * len(letters)


def clean_pairs(rows):
    available, all_pairs, counts = {}, set(), Counter()
    seen_uz, seen_kk = set(), set()
    for line, (uz, kk) in enumerate(rows, 1):
        if uz is None or kk is None:
            raise ValueError("Wikimedia language files have unequal line counts")
        counts["input"] += 1
        pair = uz.strip(), kk.strip()
        left, right = map(normalize, pair)
        if left and right:
            all_pairs.add((left, right))
        lengths = len(left.split()), len(right.split())
        if min(lengths) < 4 or max(lengths) > 80 or max(lengths) > 2 * min(lengths):
            counts["length_rejected"] += 1
        elif not mostly_script(uz, "LATIN") or not mostly_script(kk, "CYRILLIC"):
            counts["script_rejected"] += 1
        elif left in seen_uz or right in seen_kk:
            counts["either_language_duplicates"] += 1
        else:
            available[pair] = line
            seen_uz.add(left)
            seen_kk.add(right)
    return available, all_pairs, {key: counts[key] for key in
                                  ("input", "length_rejected", "script_rejected", "either_language_duplicates")}


def screen_embedded_sentences(pairs, benchmark):
    """Catch benchmark sentences embedded in longer Wikimedia alignment units."""
    references = [{normalize(row[column]) for row in benchmark} for column in (1, 2)]
    prefixes = [defaultdict(list), defaultdict(list)]
    for index, texts in zip(prefixes, references, strict=True):
        for text in texts:
            words = text.split()
            if len(words) >= 4:
                index[tuple(words[:4])].append(f" {text} ")

    def overlaps(text, index, references):
        padded = f" {normalize(text)} "
        words = padded.split()
        for start in range(len(words) - 3):
            if any(reference in padded for reference in index.get(tuple(words[start:start + 4]), ())):
                return True
        segments = SENTENCE_END.split(text)
        return len(segments) > 1 and any(has_near_match(normalize(segment), references) for segment in segments)

    return [pair for pair in pairs if not any(overlaps(text, index, refs)
                                            for text, index, refs in zip(pair, prefixes, references, strict=True))]


def split_pairs(eligible, train_count, validation_count):
    shuffled = list(eligible)
    random.Random(SEED).shuffle(shuffled)
    validation = shuffled[:validation_count]
    train, excluded = disjoint_training(shuffled[validation_count:], validation, has_near_match)
    if len(validation) < validation_count or len(train) < train_count:
        raise ValueError(f"eligible corpus supports {len(train)} training and {len(validation)} validation pairs "
                         f"after split screening, requested {train_count} and {validation_count}")
    return train[:train_count], validation, len(train), excluded


def write_splits(output, train, validation, line_numbers):
    output.mkdir(parents=True)
    files = {}
    for name, pairs in (("train", train), ("validation", validation)):
        for column, language in enumerate(("uz", "kk")):
            path = output / f"{name}.{language}.txt"
            path.write_text("".join(pair[column] + "\n" for pair in pairs), encoding="utf-8", newline="\n")
            files[path.name] = file_hash(path)
        path = output / f"{name}.opus-lines.txt"
        path.write_text("".join(f"{line_numbers[pair]}\n" for pair in pairs), encoding="utf-8", newline="\n")
        files[path.name] = file_hash(path)
    return files


def prepare(args):
    if args.train_count <= 0 or args.validation_count <= 0:
        raise ValueError("split sizes must be positive")
    if args.output.exists() or args.output.resolve().is_relative_to(ROOT):
        raise ValueError("choose a new output directory outside the submission repository")
    for path, expected in ((args.candidate_csv, CANDIDATE_SHA256), (args.wikimedia_zip, WIKIMEDIA_SHA256)):
        if file_hash(path) != expected:
            raise ValueError(f"{path.name} does not match the pinned SHA-256")
    dev, _ = align(args.data_dir, "dev")
    devtest, audit = align(args.data_dir, "devtest")
    manifest_hash = verify_manifest(MANIFEST, devtest, audit, args.dataset_revision)
    manifest_commit = require_committed_manifest(MANIFEST)
    with ZipFile(args.wikimedia_zip) as archive:
        with (io.TextIOWrapper(archive.open("wikimedia.kk-uz.uz"), encoding="utf-8") as uz,
              io.TextIOWrapper(archive.open("wikimedia.kk-uz.kk"), encoding="utf-8") as kk):
            line_numbers, licensed_pairs, source_counts = clean_pairs(zip_longest(uz, kk))
    candidate_counts = audit_candidate(args.candidate_csv, dev + devtest, licensed_pairs)
    screened, screen_counts = screen_pairs(line_numbers, dev + devtest, has_near_match)
    eligible = screen_embedded_sentences(screened, dev + devtest)
    train, val, eligible_train, exclusions = split_pairs(eligible, args.train_count, args.validation_count)
    evidence = {
        "candidate": {"revision": CANDIDATE_REVISION, "sha256": CANDIDATE_SHA256,
                      "counts": candidate_counts, "used_for_training": False},
        "training_source": {"release": WIKIMEDIA_RELEASE, "sha256": WIKIMEDIA_SHA256,
                            "archive_sha1": WIKIMEDIA_REVISION, "license": "CC BY-SA 4.0",
                            "counts": source_counts},
        "flores_revision": args.dataset_revision, "manifest_sha256": manifest_hash, "manifest_commit": manifest_commit,
        "benchmark_counts": {"dev": len(dev), "devtest": len(devtest)},
        "near_threshold": NEAR_THRESHOLD, "benchmark_filter": screen_counts,
        "embedded_benchmark_rejected": len(screened) - len(eligible), "seed": SEED,
        "train_validation_excluded": exclusions, "eligible_train_after_validation": eligible_train,
        "train_count": len(train), "validation_count": len(val),
        "split_sha256": write_splits(args.output, train, val, line_numbers),
    }
    report = json.dumps(evidence, indent=2) + "\n"
    (args.output / "split-audit.json").write_text(report, encoding="utf-8", newline="\n")
    print(report, end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-csv", required=True, type=Path)
    parser.add_argument("--wikimedia-zip", required=True, type=Path)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--dataset-revision", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--train-count", type=int, default=5000)
    parser.add_argument("--validation-count", type=int, default=250)
    try:
        prepare(parser.parse_args())
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
