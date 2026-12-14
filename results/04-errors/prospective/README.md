[Team Wolves](../../../README.md) / [Report](../../../results/final/report.md) / [Evidence index](../../../SUBMISSION.md)

# Did the translation keep the named participant?

In the apple example, Direct used a pronoun where the source named Ali. The English route kept the name. In the book example, different spellings of Айжан make the result sensitive to the alias rule. Both examples are original and separate from the benchmark.

[Locked source graphs](examples.json) · [Run settings](runs/20261214T042411Z-translations.settings.json) · [Parent analysis](../README.md)

## How to interpret the four relations

The [CPU run](runs/20261214T042411Z-translations.settings.json) verified the pinned weights. The [outputs](runs/20261214T042411Z-translations.jsonl) cover both locked examples. The [annotations](runs/annotations.json) and [scores](runs/scores.json) are AI-assisted and await independent bilingual review.

| Example | Direct | English | Pivot |
| --- | --- | --- | --- |
| Ali and the apples | 3/4 | 4/4 | 4/4 |
| Aizhan and the books | 3/4 | 3/4 | 3/4 |

Each score counts agent, theme, quantity and destination. Direct replaces Ali with the pronoun Ол. English retains Ali and Pivot names Али. For Айжан, Direct gives Ayjon and English gives Ajhan, which Pivot copies. The conservative annotation leaves both spellings unmatched pending transliteration review. Accepting both as aliases would give 4/4 on all three book outputs. These two examples cannot establish a route advantage.

Reproduce from the repository root with a fresh output path.

```sh
D=results/04-errors/prospective/runs
python3 -m src.error_analysis.prospective score --translations "$D/20261214T042411Z-translations.jsonl" --annotations "$D/annotations.json" --output /tmp/m4-recheck.json
```
## What we fixed before inference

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
