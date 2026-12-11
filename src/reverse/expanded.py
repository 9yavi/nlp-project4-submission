"""Run M1's secondary systems on the reverse dev sample or frozen matched subset."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from src.dataset.prepare import MANIFEST, ROOT, read_jsonl
from src.reverse.run import require_committed_manifest, score

SUBSET = MANIFEST.with_name("expanded-devtest.json")
M1_REVISION = "2b342b33a3d869965724dca1108bee61f553875d"
SYSTEMS = {
    "m2m100": ["55c2e61bbf05dfb8d7abccdc3fae6fc8512fd636"],
    "opus": ["be5007c9e9ab775de82c5d7409ae7d2b330190cc", "f9d8f6cd9d95d2f8ce34943c1f6cfe610d3bbf92"],
}


def matched_subset(baseline, settings, full_path, subset_path):
    full_raw = full_path.read_bytes()
    full = json.loads(full_raw)
    subset = json.loads(subset_path.read_bytes())
    if subset["parent_manifest_sha256"] != hashlib.sha256(full_raw.replace(b"\r\n", b"\n")).hexdigest():
        raise ValueError("expanded set does not descend from the frozen devtest manifest")
    if any(subset[name] != full[name] for name in ("dataset", "dataset_revision", "split", "source_lang", "target_lang")):
        raise ValueError("expanded-set metadata differs from the frozen benchmark")
    full_ids, subset_ids = full["ids"], subset["ids"]
    if len(subset_ids) != 100 or subset_ids != full_ids[:100]:
        raise ValueError("expanded IDs must be the previously declared first 100 IDs")
    if ([row["id"] for row in baseline] != full_ids or settings.get("ids") != full_ids
        or settings.get("frozen_manifest_sha256") != hashlib.sha256(full_raw).hexdigest()):
        raise ValueError("full reverse NLLB baseline does not match the frozen IDs")
    return baseline[:len(subset_ids)]


def verify_pairs(baseline, predictions):
    def keys(rows):
        return [(row["id"], row["source"], row["reference"]) for row in rows]

    if keys(baseline) != keys(predictions):
        raise ValueError("secondary route does not match baseline IDs, source and reference order")


def run_m1(directory, module, arguments):
    result = subprocess.run([sys.executable, "-X", "utf8", "-m", module, *map(str, arguments)], cwd=directory,
                            capture_output=True, text=True, encoding="utf-8", check=True)
    return result.stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m1-dir", required=True, type=Path, help="Separate export or checkout of M1's reviewed runner")
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--stage", choices=("dev", "devtest"), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    try:
        baseline_path = args.baseline.resolve()
        settings_path = baseline_path.with_suffix(".settings.json")
        directory = args.output_dir.resolve()
        if not all(path.is_relative_to(ROOT / "runs") for path in (baseline_path, directory)):
            raise ValueError("keep benchmark inputs and output files under the ignored runs/ directory")
        rows = list(read_jsonl(baseline_path))
        settings = json.loads(settings_path.read_bytes())
        if settings["split"] != args.stage or settings["direction"] != "reverse" or len(rows) != settings["sentence_pairs"]:
            raise ValueError("baseline settings do not match the actual reverse run")
        if settings["output_sha256"] != hashlib.sha256(baseline_path.read_bytes()).hexdigest():
            raise ValueError("the baseline file does not match its sidecar SHA-256")
        directory.mkdir(parents=True, exist_ok=False)
        manifest_args = []
        if args.stage == "devtest":
            require_committed_manifest(MANIFEST)
            require_committed_manifest(SUBSET)
            rows = matched_subset(rows, settings, MANIFEST, SUBSET)
            baseline_path = directory / "nllb-matched.jsonl"
            settings_path = baseline_path.with_suffix(".settings.json")
            payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")
            baseline_path.write_bytes(payload)
            settings = {**settings, "sentence_pairs": len(rows), "ids": [row["id"] for row in rows],
                        "output_sha256": hashlib.sha256(payload).hexdigest(),
                        "parent_manifest_sha256": settings["frozen_manifest_sha256"],
                        "frozen_manifest_sha256": hashlib.sha256(SUBSET.read_bytes()).hexdigest(),
                        **score(rows, {"direct": "direct", "pivot": "pivot"})}
            settings["parent_generation_seconds"] = settings.pop("generation_seconds")
            settings["parent_model_load_seconds"] = settings.pop("model_load_seconds")
            settings["latency_method"] = "Subset rescored from the full run; no subset generation time was measured."
            settings["empty_pivot_intermediates"] = sum(not row["pivot_en"].strip() for row in rows)
            settings_path.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
            manifest_args = ["--manifest", SUBSET]
        summary = {"stage": args.stage, "sentence_pairs": len(rows), "m1_runner_revision": M1_REVISION,
                   "nllb": settings, "secondary_systems": {}}
        for model, routes in (("m2m100", ("direct", "pivot")), ("opus", ("pivot",))):
            revisions = [item for revision in SYSTEMS[model] for item in ("--revision", revision)]
            for route in routes:
                output = directory / f"{model}-{route}.jsonl"
                run_m1(args.m1_dir, "src.forward.run_extra", [baseline_path, "--settings", settings_path,
                       "--system", model, "--route", route, "--direction", "reverse", *revisions,
                       *manifest_args, "--device", args.device, "--output", output])
                verify_pairs(rows, list(read_jsonl(output)))
                result = run_m1(args.m1_dir, "src.forward.score", [output, "--stage", args.stage, "--route", route,
                                "--settings", output.with_suffix(".settings.json"), *manifest_args])
                summary["secondary_systems"][f"{model}-{route}"] = json.loads(result)
                print(f"Validated and scored {model} {route} on {len(rows)} aligned IDs", flush=True)
        (directory / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    except subprocess.CalledProcessError as error:
        parser.exit(1, f"M1 command failed ({error.returncode}): {error.stderr.strip()}\n")
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
