"""Audit local expanded MT coverage without printing restricted text."""
import argparse
import hashlib
import json
from pathlib import Path

MANIFEST = "f47b560a8ecc550a0b9f96cb29a5b25431511eb2e245988eaca5054913299d91"
BASELINES = {
    "af20a898848dcf6e2295bce646482627ef6a9a18efa46e2ce4e08b4dc428d72a": "reverse",
    "c74bd4239ba08462ce9e56a5b14278b6f29ee35ed8019f08a9601a3f7a775e48": "forward",
}
ROUTES = ("m2m100-direct", "m2m100-pivot", "opus-pivot", "hymt3-direct", "hymt3-pivot")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def records(data, ids, name):
    lines = data.splitlines()
    if len(lines) != len(ids):
        raise ValueError(f"{name}: expected {len(ids)} rows, found {len(lines)}")
    for number, (line, key) in enumerate(zip(lines, ids), 1):
        row = json.loads(line)
        if not isinstance(row, dict) or row.get("id") != key:
            raise ValueError(f"{name}: ID mismatch at row {number}")
        yield row


def audit(ids, baseline, orientation, runs):
    pairs = [(r["source"], r["reference"]) for r in records(baseline, ids, "baseline")]
    summary = {}
    for direction in ("forward", "reverse"):
        for route in ROUTES:
            name = f"{direction}/{route}"
            data = (runs / (name + ".jsonl")).read_bytes()
            fields = ["translation"]
            if route.endswith("-pivot"):
                fields.append("pivot_en")
            empty = {field: 0 for field in fields}
            for i, row in enumerate(records(data, ids, name)):
                pair = pairs[i] if direction == orientation else pairs[i][::-1]
                if (row.get("source"), row.get("reference")) != pair:
                    raise ValueError(f"{name}: pair mismatch at row {i+1}")
                if row.get("error") or row.get("failed"):
                    raise ValueError(f"{name}: unresolved error at row {i+1}")
                for field in fields:
                    if not isinstance(row.get(field), str):
                        raise ValueError(f"{name}: invalid {field} at row {i+1}")
                    empty[field] += not row[field].strip()
            summary[name] = dict(rows=len(ids), empty=empty, sha256=digest(data))
    return summary


def check(manifest, baseline, runs):
    raw = manifest.read_bytes().replace(b"\r\n", b"\n")
    if digest(raw) != MANIFEST:
        raise ValueError("expected original frozen-devtest.json")
    data = baseline.read_bytes()
    orientation = BASELINES.get(digest(data))
    if not orientation:
        raise ValueError("expected an unchanged full NLLB paired baseline")
    return audit(json.loads(raw)["ids"], data, orientation, runs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("manifest", "baseline", "runs"):
        parser.add_argument("--" + arg, required=True, type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(check(**vars(args)), indent=2))
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Coverage check failed: {error}\n")
