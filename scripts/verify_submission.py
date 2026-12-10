"""Check the files available to a grader in a fresh checkout."""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STARTER_FILES = (
    "README.md",
    "SUBMISSION.md",
    "CONTRIBUTIONS.md",
    "docs/experiment-protocol.md",
    "requirements.txt",
    "src/translate.py",
    "tests/test_translation.py",
    "tests/fixtures/translations.jsonl",
)
FINAL_KEYS = (
    "dataset_manifest",
    "metrics",
    "judgments",
    "calibration",
    "error_analysis",
    "report",
    "presentation",
)
FINAL_MANIFEST = "results/final/manifest.json"


def check_file(root, relative):
    if not isinstance(relative, str) or not relative.strip():
        raise ValueError("expected a nonempty repository-relative file path")
    path = Path(relative)
    resolved = (root / path).resolve()
    if path.is_absolute() or not resolved.is_relative_to(root):
        raise ValueError(f"{relative}: path must stay inside the repository")
    if not resolved.is_file() or not resolved.stat().st_size:
        raise ValueError(f"{relative}: missing or empty")
    return resolved


def verify(root, final=False):
    root = root.resolve()
    for relative in STARTER_FILES:
        check_file(root, relative)

    if final:
        manifest_path = check_file(root, FINAL_MANIFEST)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise ValueError(f"{FINAL_MANIFEST}: expected a JSON object")
        for key in FINAL_KEYS:
            if key not in manifest:
                raise ValueError(f"{FINAL_MANIFEST}: missing key {key}")
            try:
                check_file(root, manifest[key])
            except ValueError as error:
                raise ValueError(f"{FINAL_MANIFEST}: {key}: {error}") from error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final", action="store_true", help="Check final evidence files.")
    args = parser.parse_args()
    try:
        verify(ROOT, final=args.final)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print("Final evidence paths verified." if args.final else "Submission starter verified.")


if __name__ == "__main__":
    main()
