"""Extract the traceable Apertium story pairs present in the candidate corpus."""

import argparse
import hashlib
import json
from pathlib import Path

from src.dataset.prepare import ROOT, normalize

CORPUS_REVISION = "d13f750950ca7a5cf0f2931a6e315b0ea3fc30e3"
APERTIUM_REVISION = "655fe68028d8560ec28f5ec37e6b5a660e704bc1"
STORY_ROWS = range(204, 251)
BLOBS = {
    "Languages.uz-kz.uz": "ae781752a5de166e8283abec2a0181f16e01d75c",
    "Languages.uz-kz.kz": "840a6dbe69c6cac0748720bbac3de0d62df09e10",
    "uzb-big.txt": "9f2b33d8be01d0e93a81fc6188498a9b5ddd52ef",
    "kaz-big.txt": "f01200b8167a549d772f21a1a1820585887a5b57",
    "COPYING": "10926e87f113fb026c366866d6fa466061562870",
}


def source_lines(directory, name):
    payload = (directory / name).read_bytes()
    digest = hashlib.sha1(f"blob {len(payload)}\0".encode() + payload).hexdigest()
    if digest != BLOBS[name]:
        raise ValueError(f"{name} differs from its pinned Git blob")
    return payload.decode("utf-8-sig").splitlines()


def matching_story_pairs(candidate, uzbek, kazakh):
    candidate_keys = {(normalize(uz), normalize(kk)) for uz, kk in candidate}
    selected = []
    for number in STORY_ROWS:
        translations = []
        for lines in (uzbek, kazakh):
            label, tab, text = lines[number - 1].partition("\t")
            if not tab or label != str(number) or not text.strip():
                raise ValueError(f"Apertium row marker or text is invalid at {number}")
            translations.append(text.strip())
        if tuple(map(normalize, translations)) in candidate_keys:
            selected.append((number, *translations))
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.is_relative_to(ROOT) and not output.is_relative_to(ROOT / "data"):
        parser.error("keep training text outside the repository or under ignored data/")
    source_lines(args.inputs, "COPYING")
    uz = source_lines(args.inputs, "Languages.uz-kz.uz")
    kk = source_lines(args.inputs, "Languages.uz-kz.kz")
    selected = matching_story_pairs(zip(uz, kk, strict=True), source_lines(args.inputs, "uzb-big.txt"),
                                    source_lines(args.inputs, "kaz-big.txt"))
    if len(selected) != 39:
        raise ValueError(f"expected 39 verified bilingual story pairs, found {len(selected)}")
    output.mkdir(parents=True, exist_ok=False)
    for name, column in (("train.uz.txt", 1), ("train.kk.txt", 2)):
        (output / name).write_text("".join(row[column] + "\n" for row in selected),
                                       encoding="utf-8", newline="\n")
    audit = {
        "candidate_revision": CORPUS_REVISION, "apertium_revision": APERTIUM_REVISION,
        "candidate_pairs": len(uz), "source_rows_considered": len(STORY_ROWS),
        "normalized_bilingual_matches": len(selected),
        "matched_apertium_row_numbers": [row[0] for row in selected], "git_blob_sha1": BLOBS,
    }
    (output / "selection.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(f"Selected {len(selected)} verified Apertium pairs from {len(uz)} candidate pairs.")


if __name__ == "__main__":
    main()
