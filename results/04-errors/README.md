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

## Evidence status

The checked-in fixture evidence demonstrates the trace and output format; it is
**not** a reportable result from held-out FLORES+. The aggregate
[analysis.json](analysis.json), [representative cases](cases.jsonl), and
[cross-group handoff](cross-group-handoff.json) were generated from the two
checked-in synthetic fixture rows. Real paired held-out JSONL must replace the
fixture input before publication.

## Representative fixture findings

1. `fixture-01` keeps the numeric fact `9` in direct and pivot output, but the
   heuristic source facts include a separate locative-time spelling and an
   ordinary train name probe. This example should be bilingual-reviewed rather
   than treated as automatic fact loss.
2. `fixture-02` preserves the name and quantity through the English
   intermediate, while the direct and pivot entries use Cyrillic/Latin spellings
   that require normalized person-name handling and a bilingual meaning check.

## Cross-group handoff

M3 should receive the stable-ID cases, route labels and hidden mappings without
changing M4's original text. M5 should cite aggregate route facts and explicitly
label held-out versus fixture evidence. M2/M1 must provide aligned direct,
reference and pivot records with no dropped IDs. M4 retains unresolved cases for
human bilingual review and does not infer frequency from fixture examples.
