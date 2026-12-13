# Prospective Facts Graph experiment

[`examples.json`](examples.json) freezes two original source examples and
explicit source graphs before inference: one Uzbek→Kazakh and one
Kazakh→Uzbek. Each graph specifies entities, quantity properties, and directed
agent/theme/destination relations. The examples are not FLORES+ sentences.
Their source renderings and English glosses still need independent bilingual
verification.

## Run the pinned NLLB experiment

This reuses the Task 02 NLLB revision and `src.reverse.run` generation path:
seed 42, four beams, 128-token cap, deterministic decoding, float32. If using a
local model copy, `--model-dir` verifies the pinned weights hash before loading.
Replace `TIMESTAMP` with a fresh UTC timestamp for each run; raw translations
and a settings sidecar are written under `runs/` without overwriting prior
evidence.

```sh
python3 -m src.error_analysis.prospective translate \
  --examples results/04-errors/prospective/examples.json \
  --output results/04-errors/prospective/runs/TIMESTAMP-translations.jsonl \
  --device cpu \
  --model-dir "$NLLB_LOCAL"
```

The settings sidecar records the model revision, weights hash when local,
settings, UTC timestamps, input hash, output hash and timings. The JSONL
preserves each source, locked graph, direct output, English intermediate and
pivot output.

## Annotate and evaluate

After inference, independently annotate the three route outputs using canonical
source node IDs for preserved facts and new IDs for altered facts. Use the
following JSON structure, with a reviewer and UTC annotation timestamp later
than the run sidecar's `finished_at`:

```json
{
  "schema_version": 1,
  "annotator": "reviewer-id",
  "annotated_at": "YYYY-MM-DDTHH:MM:SSZ",
  "examples": [
    {
      "id": "uzn-to-kaz-fruit-delivery",
      "route_graphs": {
        "direct": {"nodes": [], "edges": []},
        "pivot_en": {"nodes": [], "edges": []},
        "pivot": {"nodes": [], "edges": []}
      }
    }
  ]
}
```

Run the explicit graph scorer (the annotation file must cover both examples):

```sh
python3 -m src.error_analysis.prospective score \
  --examples results/04-errors/prospective/examples.json \
  --translations /path/to/timestamped-translations.jsonl \
  --annotations /path/to/reviewed-annotations.json \
  --output results/04-errors/prospective/runs/TIMESTAMP-scores.json
```

The scorer verifies the translation JSONL checksum, exact frozen example IDs
and source graphs, genuine-inference marker, output sidecar, and pinned NLLB
settings before accepting annotations. It rejects annotations timestamped
before inference.

Scores expose preserved, omitted and additional directed edges and exact
subject/object reversals. These are checks on manual graph annotations, not an
automatic semantic metric. Lexical equivalence, morphology, implicit facts and
ambiguous relation paraphrases require human judgment; two hand-authored
examples cannot estimate general performance.

## Current execution status

No model translations or scores are claimed until the pinned inference and
reviewed graph annotations exist. The available checkout was inspected on
2026-12-13: PyTorch and Transformers were not installed, no local NLLB
checkpoint was found in the searched shared cache/workspace locations, no
`nvidia-smi` executable was available, and DNS lookup for `huggingface.co`
failed. Consequently the pinned model could not be fetched or run in this
environment. The committed examples and runner preserve the graph-first design
for execution when the model runtime and checkpoint are available.
