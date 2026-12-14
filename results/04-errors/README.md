[Team Wolves](../../README.md) / [Report](../../results/final/report.md) / [Evidence index](../../SUBMISSION.md)

# Where did a fact change?

For item **571**, the English translation already omitted the August 10 delivery. For item **230**, English retained 15:00 UTC and the Kazakh output dropped it. Looking only at the final translation would hide this difference.

| Evidence | What it can show |
| --- | --- |
| [Forward](analysis.json) and [reverse](reverse/analysis.json) summaries | Heuristic signals across 1,012 pairs in each direction |
| [Forward cases](cases.jsonl) and [reverse cases](reverse/cases.jsonl) | Which step first changed a selected fact |
| [Three-round votes](judge-cases.json) | How the judge rated the same six examples |
| [Original graph experiment](prospective/README.md) | Four explicit relations per example, scored provisionally |

## Selection and privacy

M4 traces the original NLLB direct and English-pivot outputs by frozen ID. Full
source, reference, hypothesis and graph traces remain in authorized private
storage. The checked-in `analysis.json`, `candidate-ids.jsonl`, `cases.jsonl`,
and handoff files contain aggregate or short, hand-inspected case observations
only; no full benchmark sentence is published. Independent bilingual review
remains pending.

## Reproduce a safe aggregate

The CLI validates the six required string fields, unique IDs, frozen order,
direction-specific run settings and file hashes. Empty hypotheses remain in the
denominator and are counted. The public output contains aggregates and candidate
IDs only. It never writes raw sentences, fact-node labels, local file paths, or
graph traces to the checkout. It does not overwrite the human-reviewed
`cases.jsonl`.

```sh
FWD=/path/to/authorized/devtest-1012.jsonl
FWD_SETTINGS=/path/to/authorized/devtest-1012.settings.json
REV=/path/to/authorized/nllb-devtest-1012.jsonl
REV_SETTINGS=/path/to/authorized/nllb-devtest-1012.settings.json
PRIVATE=/path/to/private/m4-output

python3 -m src.error_analysis.analyze "$FWD" \
  --direction "uzn_Latn → kaz_Cyrl" \
  --manifest results/02-data/frozen-devtest.json \
  --settings "$FWD_SETTINGS" \
  --output-dir results/04-errors \
  --private-output-dir "$PRIVATE/forward"

python3 -m src.error_analysis.analyze "$REV" \
  --direction "kaz_Cyrl → uzn_Latn" \
  --manifest results/02-data/frozen-devtest.json \
  --settings "$REV_SETTINGS" \
  --paired-forward "$FWD" \
  --output-dir results/04-errors/reverse \
  --private-output-dir "$PRIVATE/reverse"
```

`--paired-forward` is required for reverse runs and verifies the exact
source/reference swap by frozen ID. `--private-output-dir` is optional, but
when supplied it must be explicit,
outside both repository checkouts, and contain no symlinked path components.
Raw detail is written only there. Safe aggregate output must remain within this
submission checkout; symlinked output components/files are rejected. The
included forward and reverse runs used these commands with outputs in
`results/04-errors/` and `results/04-errors/reverse/`; private traces are not
committed.

## Held-out evidence provenance

Provenance: M1 encrypted archive SHA-256
`a21c46910b7ed2bd2153dd3392be88753e7ec5e74da95dafd40afe5d38bc8e69`; extracted
paired JSONL SHA-256
`c74bd4239ba08462ce9e56a5b14278b6f29ee35ed8019f08a9601a3f7a775e48`; settings
SHA-256 `d04ee4cd84d6c06eac02efe13da2e6f6cc5d03358f5d9c382d6e79de08703440`;
frozen manifest SHA-256
`f47b560a8ecc550a0b9f96cb29a5b25431511eb2e245988eaca5054913299d91`. All 1,012
rows were checked in frozen order with zero duplicate IDs and zero empty direct,
English-intermediate or pivot outputs.

The run used `facebook/nllb-200-distilled-600M` revision
`f8d333a098d19b4fd9a8b18f94170487ad3f821d`, FLORES+ revision
`286d1e920e5ad8cf3a5bbbb5baac111d13d082de`, seed 42, four beams, 128 maximum
new tokens, deterministic decoding, CPU float32 and batch size 8.

## Forward held-out evidence

| Route/text | Current extractor v3: overlap with source facts |
| --- | ---: |
| Direct | 772 / 2,338 (33.0197%) |
| English intermediate | 548 / 2,338 (23.4388%) |
| Pivot | 677 / 2,338 (28.9564%) |
| Human reference | 727 / 2,338 (31.0950%) |

These are heuristic overlaps, **not translation or fact-preservation accuracy**.
The reference itself overlaps only 31.10% under v3, so the extraction plainly
misses valid correspondences. It counts normalized numbers, selected Uzbek,
English and Kazakh number words, clock forms, and title-cased spans. It misses
relations, morphology and many spellings; exact normalization can also miss or
falsely join transliterations, names, compounds and units. A clock can be
counted both as a time span and as its component numbers. It does not cover
all number-word inflections, ordinals, fractions, calendar expressions, or
lowercase/non-title-cased names.

### Extractor compatibility note

The earlier implementation did not recognize Kazakh Cyrillic number words and
did not canonicalize Uzbek apostrophe spellings for “nine” and “ten”. Under that
v1 extractor, the regression totals were Direct 651, English 546, Pivot 562 and
Reference 613, each out of 2,338. V2 added selected Kazakh Cyrillic number
words. V3 canonicalizes Uzbek apostrophe spellings for “nine” and “ten” and
recognizes the Kazakh form `бірі`. V1→v2 changed preserved counts by +110
Direct, +0 English, +105 Pivot and +99 Reference. V2→v3 changed forward counts
by +11 Direct, +2 English, +10 Pivot and +15 Reference, with the denominator
unchanged. Reverse source-fact denominator changed from 2,290 to 2,303; the
preserved-count changes were +2 Direct, +13 English, +2 Pivot and +1 Reference.
This is a method change, not new translation evidence. The checked-in analysis
files use v3. Do not compare extractor versions as if the metric were
unchanged, and do not report any version as semantic accuracy or corpus error
frequency.

## Forward case traces (bilingual review pending)

The examples are retrospective checks of existing outputs, selected to trace
facts through the available route, not a random sample. ID 43 is a retained
quantity, ID 571 contrasts an English-hop event deletion with Direct, ID 230
isolates an English-to-target time deletion, and ID 0 is a candidate lexical
category shift. Observations in
[`cases.jsonl`](cases.jsonl) intentionally summarize rather than reproduce the
restricted sentences.

| ID | Trace | First changed hop | Status |
| --- | --- | --- | --- |
| 0 | A four-month-old mouse is rendered as a cat. | Direct Uzbek→Kazakh and English→Kazakh Pivot output. | Candidate lexical error; bilingual confirmation pending. |
| 43 | The 600 Mbit/s throughput quantity is retained by reference, Direct, English and Pivot. | No detected change for this quantity. | Numeric observation high confidence; bilingual review pending. |
| 571 | July 6 and 9 survive English and Pivot. A separate August 10 London delivery appears in Reference and Direct but disappears from English and Pivot. | Uzbek→English for the later delivery fact. | Date/event presence high confidence; bilingual review pending. |
| 230 | Reference and English retain 15:00 UTC alongside 8:30 local time; Direct and Pivot omit the UTC time. | English→Kazakh in Pivot; Direct also omits it independently. | Numeric time observation high confidence; bilingual review pending. |

The key error patterns observed in these checked examples are candidate lexical
category substitution, deletion of a later event in the first hop, and deletion
of a time conversion in the second hop, plus a shared direct-route omission.
The lexical interpretation for ID 0 remains unverified pending bilingual
review. These examples do not establish prevalence. Potential role, negation,
script and morphology errors need separate bilingual annotation; the heuristic
is not used to label them.

## Reverse held-out evidence

M2 provided the original reverse direct and English-pivot baseline through the
authorized handoff. Input JSONL SHA-256:
`af20a898848dcf6e2295bce646482627ef6a9a18efa46e2ce4e08b4dc428d72a`; settings
SHA-256 `970f41ae0a17023dea8deb3be635c9959e260b9536543a255d291e8786ea38ed`;
manifest SHA-256
`f47b560a8ecc550a0b9f96cb29a5b25431511eb2e245988eaca5054913299d91`. The
user-supplied verification report passed; the analyzer independently checked
all six fields, exact 1,012 frozen IDs, reverse language tags, settings/output
hash, and exact forward source/reference swap. There are zero duplicate IDs
and zero empty values in source, reference, direct, English intermediate, or
pivot.

Run settings match the forward model, dataset revision, seed 42, four beams,
128 maximum new tokens and deterministic decoding; M2 ran float32 on GPU. The
original run timestamp is 2026-12-10T18:07:47Z.

| Route/text | Extractor v3 overlap with source facts |
| --- | ---: |
| Direct | 726 / 2,303 (31.5241%) |
| English intermediate | 549 / 2,303 (23.8385%) |
| Pivot | 617 / 2,303 (26.7911%) |
| Human reference | 727 / 2,303 (31.5675%) |

These are heuristic overlaps, not accuracy estimates. V2→v3 recognizes a
Kazakh number-word form, increasing detected source facts by 13 and changing
route counts as described above. All four route totals are recorded in
`reverse/analysis.json`. Reverse script
diagnostics from the safe summary:

| Text | Latin-only | Cyrillic-only | Mixed | Other/no script | Empty | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct | 1,011 | 0 | 1 | 0 | 0 | 1,012 |
| English intermediate | 1,012 | 0 | 0 | 0 | 0 | 1,012 |
| Pivot | 1,012 | 0 | 0 | 0 | 0 | 1,012 |
| Human reference | 1,012 | 0 | 0 | 0 | 0 | 1,012 |

Script categories are character-presence diagnostics, not language detection:
Latin-only means at least one Latin letter and no Cyrillic letters; Cyrillic-only
the converse; mixed has both; other has letters but neither; empty has no
non-whitespace content. Every route count sums to 1,012. The single mixed-script
Direct row needs inspection; the aggregate does not certify grammatical Uzbek.

### Reverse case traces (bilingual review pending)

| ID | Trace | First changed hop | Status |
| --- | --- | --- | --- |
| 23 | The 26-nomination count survives Direct, English and Pivot; the comparative claim also appears in each output. | None detected for selected facts; Direct wording is less clear. | Quantity high confidence; relation review pending. |
| 0 | English retains “mice”; Direct renders the animal as “stones” and Pivot as “chickens”; reference says mice. | Direct Kazakh→Uzbek and Pivot English→Uzbek. | Clear lexical discrepancy; bilingual confirmation pending. |

See [`reverse/cases.jsonl`](reverse/cases.jsonl) for the redacted case handoff
and [`reverse/status.json`](reverse/status.json) for validation metadata. Do not
use these two selected cases to claim prevalence.

## Facts Graph and bonus handoffs

Existing graphs are retrospective. `build_facts_graph` records detected text
roles, facts and directed `mentions` edges. `compare_facts_graphs` separately
scores manually annotated directed relations and reports both missing and
candidate-only edges; it does not infer a fact graph from language.
[`reverse/facts-graph-0.json`](reverse/facts-graph-0.json) is a redacted,
explicit graph for reverse case 0. It records species and age assertions for
the source, direct, English intermediate, pivot and reference. Its 1/2 direct
and pivot overlap is a provisional illustration, not a reliable metric or
prevalence estimate; bilingual review remains pending.
The [prospective experiment](prospective/README.md) now includes genuine NLLB translations and provisional AI graph scores for two original examples.

The runnable language-neutral exchange package is
[`exchange-test.json`](exchange-test.json), scored by:

```sh
python3 -m src.error_analysis.exchange \
  results/04-errors/exchange-test.json /path/to/partner-return.json
```

The scorer's local contract test checks both missing and candidate-only edges.
**No partner exchange has been completed**: Adham must coordinate a real group,
receive its original examples and return evidence, then run them with this
command. Do not count the local test as an exchange.

## Three-round judge comparison

[Decoded votes](judge-cases.json) come from PR #9 at a406d45. We matched every previously selected case by direction and ID before interpreting the votes. Recheck each row against the corresponding m4_reference_case_reconciliation entry in the linked handoff. A route preference applies to a whole sentence. It cannot certify a particular fact.

| Direction and ID | R1 / R2 / R3 | Final | Interpretation |
| --- | --- | --- | --- |
| Forward 0 | Tie / Pivot / Tie | Review | Both routes change the animal. Check whether the source and reference agree on number. |
| Forward 43 | Direct / Direct / Direct | Direct | Both preserve 600 Mbit/s, so quantity alone cannot explain the preference. |
| Forward 230 | Direct / Tie / Tie | Review | Both omit UTC. The blind rounds disagree despite a shared omission. |
| Forward 571 | Direct / Direct / Direct | Direct | The vote agrees with retention of the later delivery in Direct. |
| Reverse 0 | Tie / Tie / Tie | Tie | Both change the animal. A tie can mask two errors. |
| Reverse 23 | Pivot / Pivot / Pivot | Pivot | Both retain 26, so the vote does not distinguish numeric accuracy. |

We selected these illustrations for error tracing. They do not establish calibration coverage. Independent case review remains pending.

## Six cases at a glance

| Direction | Case | Takeaway | First failing hop | Evidence/review |
| --- | --- | --- | --- | --- |
| Uzbek→Kazakh | 43 | Quantity retained in both routes. | None for selected fact. | `cases.jsonl`; bilingual review pending. |
| Uzbek→Kazakh | 0 | Candidate mouse→cat category change; English intermediate still has mouse. | Direct and English→Kazakh. | `cases.jsonl`; bilingual confirmation pending. |
| Uzbek→Kazakh | 571 | Dates 6/9 retained; separate Aug 10 delivery lost in English. | Uzbek→English. | `cases.jsonl`; bilingual review pending. |
| Uzbek→Kazakh | 230 | 15:00 UTC retained by English, omitted by Pivot and Direct. | English→Kazakh; direct also loses it. | `cases.jsonl`; bilingual review pending. |
| Kazakh→Uzbek | 23 | 26 nominations survive both routes. | None detected for selected numeric fact. | `reverse/cases.jsonl`; bilingual review pending. |
| Kazakh→Uzbek | 0 | “Mice” changes to stones in Direct and chickens in Pivot. | Direct Kazakh→Uzbek; Pivot English→Uzbek. | `reverse/cases.jsonl`; bilingual confirmation pending. |

Use the numbers only as detector diagnostics, the examples only as illustrations,
and label independent bilingual case review and external exchange as pending.

## Checks

```sh
python3 -m unittest discover -s tests -p 'test_*.py'
python3 scripts/verify_submission.py
git diff --check
```
