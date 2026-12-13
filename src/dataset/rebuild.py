"""Replay the verified Wikimedia split without distributing benchmark text."""
import argparse
import io
import json
from itertools import zip_longest
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from src.dataset.expanded import (ROOT, WIKIMEDIA_SHA256, clean_pairs,
                                  file_hash, split_pairs, write_splits)


def rebuild(output):
    raw = ROOT / "data/raw/wikimedia.zip"
    report = ROOT / "results/02-reverse/adaptation-comparison.json"
    evidence = json.loads(report.read_text(encoding="utf-8"))["preparation"]
    if file_hash(raw) != WIKIMEDIA_SHA256:
        raise ValueError("unexpected Wikimedia archive")
    # The full authorized run removed no benchmark matches. This shortcut
    # is specific to that exact archive and must reproduce all six hashes.
    screen = evidence["benchmark_filter"]
    if screen["input"] != screen["eligible"] or evidence["embedded_benchmark_rejected"]:
        raise ValueError("run the full FLORES+ screening pipeline")
    with ZipFile(raw) as archive, \
            io.TextIOWrapper(archive.open("wikimedia.kk-uz.uz"), encoding="utf8") as uz, \
            io.TextIOWrapper(archive.open("wikimedia.kk-uz.kk"), encoding="utf8") as kk:
        pairs, _, counts = clean_pairs(zip_longest(uz, kk))
    if counts != evidence["training_source"]["counts"]:
        raise ValueError("cleaning counts differ from the training run")
    train, val, size, excluded = split_pairs(pairs, 13485, 250)
    if size != len(train) or excluded != evidence["train_validation_excluded"]:
        raise ValueError("split exclusions differ from the training run")
    hashes = write_splits(output, train, val, pairs)
    if hashes != evidence["split_sha256"]:
        raise ValueError("regenerated split differs from the training run")
    for name, digest in hashes.items():
        if file_hash(ROOT / "data/clean" / name) != digest:
            raise ValueError(f"committed split mismatch: {name}")
    print(f"Verified {counts['input']} raw pairs, {len(train)} train, {len(val)} validation and six hashes.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New folder for regenerated splits")
    args = parser.parse_args()
    if args.output:
        rebuild(args.output)
    else:
        with TemporaryDirectory() as folder:
            rebuild(Path(folder) / "clean")
