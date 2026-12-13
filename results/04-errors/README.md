# Task 04: Error analysis and fact preservation

M4 uses stable IDs to compare the source, target reference, direct hypothesis,
English intermediate and pivot hypothesis. It publishes no restricted sentence
text and keeps raw paired translations in the team-approved local data channel.

## Method

The Facts Graph is an explicit, deterministic trace:

- `number`: digits and a small set of Uzbek/English number words
- `time`: clock and locative-time expressions
- `name`: title-cased words as a conservative person/place/name probe
- An edge links each role (`source`, `reference`, `direct`, `pivot_en`, or
  `pivot`) to the fact nodes found in that text.

Preservation is exact normalized overlap with the source. It is a fact-presence
diagnostic, not a complete semantic judgment: two spellings can be names or
ordinary words, and some relations or reversals need bilingual review.

## Reproduction

Run M4 after M2/M1 has produced a JSONL record for every frozen ID:

```sh
python3 -m src.error_analysis.analyze runs/devtest-1012.jsonl \
  --direction "uzn_Latn → kaz_Cyrl" \
  --manifest results/02-data/frozen-devtest.json \
  --output-dir results/04-errors
```

For Kazakh → Uzbek, substitute the reverse JSONL and direction label.

```sh
python3 -m unittest discover -s tests -p 'test_*.py'
```

## Real held-out evidence

The 1,012-row forward handoff was verified against the archive and extracted
JSONL SHA-256 values declared in the protected M1 handoff. The archive is
`M1-forward-devtest-1012.tar.gz.enc`, extracted JSONL is
`c74bd4239ba08462ce9e56a5b14278b6f29ee35ed8019f08a9601a3f7a775e48`, and the
run settings are `d04ee4cd84d6c06eac02efe13da2e6f6cc5d03358f5d9c382d6e79de08703440`.
No source, reference or generated sentence text is committed here.

The current heuristic measured:

| Route | Detected source facts preserved |
| --- | ---: |
| Direct | 651 / 2,338 (27.8443%) |
| English intermediate | 546 / 2,338 (23.3533%) |
| Pivot | 562 / 2,338 (24.0376%) |
| Human-reference text | 613 / 2,338 (26.2190%) |

The reference score of about 26.2% is below 100% and therefore demonstrates
that this metric is not a reliable fact-preservation score. It counts normalized
digits, clocks and title-cased spans, misses relations and morphology, splits
some names or compounds, and cannot determine whether a transliteration or
restatement is semantically equivalent. It must not be presented as frequency
or as human-quality evidence.

## Checked held-out examples

1. **Preserved fact — ID `571`.** The source reports a 6 July dispatch and a
   9 July reading to troops in New York. The English intermediate retains both
   July dates, and the pivot retains both in Kazakh. This is a traceable success
   across the English hop and into the pivot.
2. **Changed/omitted fact — ID `230`.** The source gives 8:30 local time and
   15:00 UTC. The English intermediate retains both, but the pivot outputs only
   8:30 and omits 15:00. The error appears at the English→Kazakh pivot hop.
   The direct output also omits 15:00, so direct-route loss and pivot-route loss
   are not distinguishable by the heuristic alone.

## Cross-group handoff

M3 should receive the stable-ID cases, route labels and hidden mappings without
changing M4's original text. M5 should cite aggregate route facts and explicitly
label held-out versus fixture evidence. M2/M1 must provide aligned direct,
reference and pivot records with no dropped IDs. M4 retains unresolved cases for
human bilingual review and does not infer frequency from fixture examples.
