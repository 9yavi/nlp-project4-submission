"""Validate pinned FLORES+ JSONL exports and freeze the devtest IDs."""

import argparse
import hashlib
import json
import re
import unicodedata
from pathlib import Path

DATASET = "openlanguagedata/flores_plus"
UZBEK = "uzn_Latn"
KAZAKH = "kaz_Cyrl"
COUNTS = {"dev": 997, "devtest": 1012}
COMMIT = re.compile(r"[0-9a-f]{40}\Z")
ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "results/02-data/frozen-devtest.json"


def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    text = text.replace("ı", "i")
    return " ".join("".join(c if c.isalnum() else " " for c in text).split())


def read_jsonl(path):
    with path.open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
            except ValueError as error:
                raise ValueError(f"{path.name}:{number}: invalid JSON") from error
            if not isinstance(row, dict):
                raise ValueError(f"{path.name}:{number}: expected an object")
            yield row


def read_language(path, split, language, expected_count):
    code, script = language.split("_")
    rows = {}
    for position, row in enumerate(read_jsonl(path), 1):
        identifier = row.get("id")
        if type(identifier) is int:
            identifier = str(identifier)
        if not isinstance(identifier, str) or not identifier.strip() or identifier != identifier.strip():
            raise ValueError(f"{path.name}:{position}: invalid ID")
        if identifier in rows:
            raise ValueError(f"{path.name}:{position}: duplicate ID")
        if (row.get("split"), row.get("iso_639_3"), row.get("iso_15924")) != (split, code, script):
            raise ValueError(f"{path.name}:{position}: unexpected split or language configuration")
        if not isinstance(row.get("text"), str) or not row["text"].strip():
            raise ValueError(f"{path.name}:{position}: empty or invalid text")
        rows[identifier] = row["text"]
    if len(rows) != expected_count:
        raise ValueError(f"{path.name}: expected {expected_count} rows, found {len(rows)}")
    return rows


def align(directory, split, expected_count=None):
    if expected_count is None:
        expected_count = COUNTS[split]
    paths = {language: directory / f"flores-{split}-{language}.jsonl" for language in (UZBEK, KAZAKH)}
    uz = read_language(paths[UZBEK], split, UZBEK, expected_count)
    kk = read_language(paths[KAZAKH], split, KAZAKH, expected_count)
    if uz.keys() != kk.keys():
        raise ValueError(f"{split}: ID sets differ between Uzbek and Kazakh")
    fingerprints = {lang: hashlib.sha256(path.read_bytes()).hexdigest() for lang, path in paths.items()}
    audit = {"count": len(uz), "unique_ids": True, "same_id_set": True,
             "same_input_order": list(uz) == list(kk), "sha256": fingerprints}
    return [(identifier, uz[identifier], kk[identifier]) for identifier in uz], audit


def fixture_alignment(path):
    seen = set()
    for row in read_jsonl(path):
        for field in ("id", "source", "reference"):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(f"fixture requires a nonempty string for {field}")
        if row["id"] in seen:
            raise ValueError("fixture has duplicate IDs")
        seen.add(row["id"])
    if not seen:
        raise ValueError("fixture is empty")
    return len(seen)


def create_manifest(directory, revision):
    if not COMMIT.fullmatch(revision):
        raise ValueError("dataset revision must be a resolved 40-character commit SHA")
    dev, dev_audit = align(directory, "dev")
    heldout, heldout_audit = align(directory, "devtest")
    dev_sets = [{normalize(row[column]) for row in dev} for column in (1, 2)]
    overlap = {lang: sum(normalize(row[column]) in seen for row in heldout)
               for lang, column, seen in zip((UZBEK, KAZAKH), (1, 2), dev_sets, strict=True)}
    if any(overlap.values()):
        raise ValueError(f"normalized dev/devtest sentence overlap: {overlap}; review before freezing")
    return {
        "dataset": DATASET, "dataset_revision": revision, "split": "devtest",
        "source_lang": UZBEK, "target_lang": KAZAKH,
        "ids": [row[0] for row in heldout],
        "selection_rule": "All validated devtest rows in Northern Uzbek export order; Kazakh joined by ID.",
        "excluded_ids": {}, "alignment": {"dev": dev_audit, "devtest": heldout_audit},
        "dev_devtest_normalized_text_overlap": overlap,
    }


def verify_manifest(path, ordered_rows, audit, dataset_revision):
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("expected a manifest JSON object")
    if (manifest.get("dataset"), manifest.get("dataset_revision"), manifest.get("split"),
        manifest.get("source_lang"), manifest.get("target_lang")) != (
        DATASET, dataset_revision, "devtest", UZBEK, KAZAKH
    ):
        raise ValueError("frozen manifest does not match the expected direction, split or dataset revision")
    if manifest.get("ids") != [row[0] for row in ordered_rows]:
        raise ValueError("ordered IDs do not match the frozen manifest")
    if manifest.get("alignment", {}).get("devtest", {}).get("sha256") != audit["sha256"]:
        raise ValueError("held-out file fingerprints do not match the frozen manifest")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--fixture", type=Path)
    group.add_argument("--data-dir", type=Path)
    parser.add_argument("--revision")
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    try:
        if args.fixture:
            if args.freeze or args.revision:
                raise ValueError("fixture mode cannot publish a benchmark manifest")
            print(f"Synthetic fixture: {fixture_alignment(args.fixture)} unique aligned IDs")
            return
        if args.revision is None:
            raise ValueError("--revision is required with --data-dir")
        manifest = create_manifest(args.data_dir, args.revision)
        if args.freeze:
            with MANIFEST.open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(json.dumps(manifest, indent=2) + "\n")
        print(json.dumps({key: manifest[key] for key in ("dataset_revision", "alignment",
                                                        "dev_devtest_normalized_text_overlap")}, indent=2))
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
