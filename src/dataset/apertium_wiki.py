"""Extract the 112 traceable Astana Wikipedia pairs added in one Apertium commit."""

import argparse
import hashlib
import json
from pathlib import Path

from src.dataset.prepare import ROOT

REVISION = "6d2c13a736eb2725a066da3460c707ad579cd145"
WIKI_PAIR_COUNT = 112
BLOBS = {"uzb-big.txt": "c658694d0d00bc8a55476fa071b1de9be395e6e1",
         "kaz-big.txt": "8a8ee86e4de744d3422e5aac00d2d44f994600b6",
         "COPYING": "10926e87f113fb026c366866d6fa466061562870"}


def wiki_rows(payload):
    lines = payload.decode("utf-8-sig").splitlines()
    if len(lines) != 159:
        raise ValueError("expected 159 lines in the pinned Apertium file")
    rows = []
    for number, line in enumerate(lines[:WIKI_PAIR_COUNT], 1):
        identifier, sep, text = line.partition("\t")
        if not sep or identifier != str(number) or not text.strip():
            raise ValueError(f"missing numbered Wikipedia text at row {number}")
        rows.append(text.strip())
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.is_relative_to(ROOT) and not output.is_relative_to(ROOT / "data"):
        parser.error("keep source data outside the repository or in ignored data/")
    payloads = {}
    for name, expected in BLOBS.items():
        payload = (args.inputs / name).read_bytes()
        if hashlib.sha1(f"blob {len(payload)}\0".encode() + payload).hexdigest() != expected:
            parser.error(f"{name} differs from its pinned Git blob")
        payloads[name] = payload
    sides = {lang: wiki_rows(payloads[f"{code}-big.txt"]) for lang, code in (("uz", "uzb"), ("kk", "kaz"))}
    output.mkdir(parents=True, exist_ok=False)
    for lang, rows in sides.items():
        (output / f"train.{lang}.txt").write_text("\n".join(rows) + "\n", encoding="utf-8", newline="\n")
    summary = {"source_revision": REVISION, "rows_considered": WIKI_PAIR_COUNT, "git_blob_sha1": BLOBS}
    (output / "selection.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {WIKI_PAIR_COUNT} paired Astana Wikipedia rows for screening.")


if __name__ == "__main__":
    main()
