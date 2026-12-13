"""Score returned language-neutral translation-exchange graph records."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Mapping

from .analyze import compare_facts_graphs


def evaluate_exchange(test: Mapping, returned: Mapping) -> dict:
    if not isinstance(test, Mapping) or not isinstance(returned, Mapping):
        raise ValueError("test and returned evidence must be JSON objects")
    if test.get("schema_version") != 1 or returned.get("schema_version") != 1:
        raise ValueError("unsupported exchange schema version")
    expected_examples = test.get("examples")
    returned_examples = returned.get("examples")
    if not isinstance(expected_examples, list) or not isinstance(returned_examples, list):
        raise ValueError("test and returned evidence must contain examples arrays")
    expected_by_id = {item.get("id"): item for item in expected_examples}
    returned_by_id = {item.get("id"): item for item in returned_examples}
    if (
        len(expected_by_id) != len(expected_examples)
        or len(returned_by_id) != len(returned_examples)
        or expected_by_id.keys() != returned_by_id.keys()
    ):
        raise ValueError("returned example IDs must match the test exactly")

    results = []
    for example_id, expected in expected_by_id.items():
        returned_example = returned_by_id[example_id]
        source_graph = expected.get("source_graph")
        systems = returned_example.get("systems")
        if not isinstance(systems, Mapping) or not systems:
            raise ValueError(f"{example_id}: returned systems must be a nonempty object")
        route_results = {}
        for route, candidate_graph in systems.items():
            if route not in ("direct", "pivot"):
                raise ValueError(f"{example_id}: unsupported route {route!r}")
            comparison = compare_facts_graphs(source_graph, candidate_graph)
            route_results[route] = {
                key: value
                for key, value in comparison.items()
                if key not in ("lost_relations", "additional_relations")
            }
            route_results[route]["lost_relation_count"] = len(
                comparison["lost_relations"]
            )
            route_results[route]["additional_relation_count"] = len(
                comparison["additional_relations"]
            )
        results.append({"id": example_id, "routes": route_results})
    return {
        "schema_version": 1,
        "test_id": test.get("test_id"),
        "examples": len(results),
        "results": results,
        "limitations": (
            "Exact directed-edge overlap is an annotation consistency check, "
            "not a semantic translation metric."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test", type=Path)
    parser.add_argument("returned", type=Path)
    args = parser.parse_args()
    try:
        test = json.loads(args.test.read_text(encoding="utf-8"))
        returned = json.loads(args.returned.read_text(encoding="utf-8"))
        print(json.dumps(evaluate_exchange(test, returned), ensure_ascii=False, indent=2))
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
