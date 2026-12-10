"""Score paired translation output against one aligned target reference per ID."""

import argparse
import hashlib
import json
from pathlib import Path

ROUTES = ("direct", "pivot")


def read_records(path):
    digest = hashlib.sha256()
    records = []
    seen_ids = set()
    with path.open("rb") as stream:
        for line_number, raw_line in enumerate(stream, 1):
            digest.update(raw_line)
            location = f"{path}:{line_number}"
            try:
                row = json.loads(raw_line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(f"{location}: invalid UTF-8 JSON") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{location}: expected a JSON object")
            for field in ("id", "source", "reference", "pivot_en", *ROUTES):
                if not isinstance(row.get(field), str):
                    raise ValueError(f"{location}: {field} must be a string")
            for field in ("id", "source", "reference"):
                if not row[field].strip():
                    raise ValueError(f"{location}: {field} must be nonempty")
            if row["id"] in seen_ids:
                raise ValueError(f"{location}: duplicate ID {row['id']!r}")
            seen_ids.add(row["id"])
            records.append(row)
    if not records:
        raise ValueError(f"{path}: no translation records")
    return records, digest.hexdigest()


def check_holdout(path, records, settings):
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("split") != "devtest":
        raise ValueError(f"{path}: expected a frozen devtest manifest")
    if manifest.get("ids") != [row["id"] for row in records]:
        raise ValueError(f"{path}: prediction IDs differ from frozen IDs or order")
    for field in ("dataset", "dataset_revision"):
        expected = manifest.get(field)
        if not isinstance(expected, str) or not expected:
            raise ValueError(f"{path}: missing {field}")
        if settings.get(field) != expected:
            raise ValueError(f"run settings do not match frozen {field}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def score(records):
    from sacrebleu.metrics import BLEU, CHRF

    references = [[row["reference"] for row in records]]
    metrics = {
        "bleu": BLEU(tokenize="13a", smooth_method="exp"),
        "chrf": CHRF(char_order=6, word_order=0, beta=2),
    }

    routes = {}
    for route in ROUTES:
        candidates = [row[route] for row in records]
        routes[route] = {
            name: round(metric.corpus_score(candidates, references).score, 6)
            for name, metric in metrics.items()
        }
        routes[route]["empty_outputs"] = sum(not text.strip() for text in candidates)
    return routes, {name: str(metric.get_signature()) for name, metric in metrics.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("translations", type=Path)
    parser.add_argument("--stage", choices=("fixture", "dev", "devtest"), required=True)
    parser.add_argument("--settings", type=Path, help="Run metadata JSON for real outputs")
    parser.add_argument("--manifest", type=Path, help="Frozen ID manifest for devtest")
    args = parser.parse_args()
    if args.stage == "devtest" and args.manifest is None:
        parser.error("--manifest is required for a devtest score")
    if args.stage != "devtest" and args.manifest is not None:
        parser.error("--manifest only applies to devtest")
    if args.stage != "fixture" and args.settings is None:
        parser.error("--settings is required for a real run")

    try:
        records, input_digest = read_records(args.translations)
        settings = None
        if args.settings:
            settings = json.loads(args.settings.read_text(encoding="utf-8"))
            if not isinstance(settings, dict):
                raise ValueError("expected a settings JSON object")
            if settings.get("split") != args.stage:
                raise ValueError("settings split does not match --stage")
            if settings.get("sentence_pairs") != len(records):
                raise ValueError("settings sentence count does not match the output")
        manifest_digest = check_holdout(args.manifest, records, settings) if args.manifest else None
        routes, signatures = score(records)
    except ModuleNotFoundError as exc:
        if exc.name != "sacrebleu":
            raise
        parser.exit(1, "Install metric dependencies from src/forward/requirements.txt.\n")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")

    report = {
        "stage": args.stage,
        "sentence_pairs": len(records),
        "scale": "0–100 (higher is better)",
        "input_sha256": input_digest,
        "frozen_manifest_sha256": manifest_digest,
        "metric_signatures": signatures,
        "run_settings": settings,
        "routes": routes,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
