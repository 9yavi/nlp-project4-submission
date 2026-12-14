[Team Wolves](../../README.md) / [Report](../../results/final/report.md) / [Evidence index](../../SUBMISSION.md)

# Northern Uzbek → Kazakh

Direct NLLB gained **0.50 BLEU** and **1.54 chrF₂** over the English route. On [item 100](number-preservation.md), however, Direct collapsed a range into a single number. The digit check below uses the original baseline as its control.

[Corpus scores](metrics.json) · [Full model comparison](../02-reverse/full-matrix.md) · [Error traces](../04-errors/README.md)

Northern Uzbek (`uzn_Latn`) → Kazakh (`kaz_Cyrl`), with English (`eng_Latn`) as the pivot.
SacreBLEU 2.6.0 reports corpus BLEU and chrF₂ on a 0–100 scale.
Every comparison within a table uses identical ordered IDs and references.

## Full held-out NLLB baseline

| Model | Route | Sentences | BLEU | chrF₂ | Empty outputs |
| --- | --- | ---: | ---: | ---: | ---: |
| NLLB-200 distilled 600M | Direct | 1012 | 13.87 | 48.33 | 0 |
| NLLB-200 distilled 600M | English pivot | 1012 | 13.37 | 46.79 | 0 |

## Early comparison on 100 items

| Model | Route | Sentences | BLEU | chrF₂ | Empty outputs |
| --- | --- | ---: | ---: | ---: | ---: |
| NLLB-200 distilled 600M | Direct | 100 | 12.67 | 49.88 | 0 |
| NLLB-200 distilled 600M | English pivot | 100 | 12.61 | 49.07 | 0 |
| M2M100-418M | Direct | 100 | 0.88 | 12.10 | 0 |
| M2M100-418M | English pivot | 100 | 0.92 | 12.70 | 0 |
| OPUS-MT | English pivot | 100 | 0.20 | 15.05 | 0 |

The 100-item table uses the independently frozen M2 subset. Its NLLB scores were recomputed
from the corresponding paired predictions in the full run. The development scores are pipeline checks.
The output-script tallies in [metrics.json](metrics.json) count Latin and Cyrillic letters by row.
They are a script diagnostic and do not establish language correctness.

## Provenance and reproduction

- FLORES+ dataset revision `286d1e920e5ad8cf3a5bbbb5baac111d13d082de`.
- NLLB checkpoint `f8d333a098d19b4fd9a8b18f94170487ad3f821d`.
- Full evaluation uses M2’s frozen manifest from `93c653e`; the expanded evaluation uses its 100-ID subset.
- All runs use seed 42, four beams, at most 128 new tokens, and deterministic decoding. The measured
  full NLLB run used CPU float32 and batched generation (batch size 8) using the batching helper
  from M2’s `bc51c03`. The normal forward CLI below generates one sentence at a time.
- Empty generations are scored as empty strings and remain in the corpus. English intermediates are
  retained with local pivot outputs. The aggregate report contains signatures and SHA-256 hashes.

Run from the repository root using Python 3.12. The manifest paths assume Task 02 is present in your checkout.
Use an authorized FLORES+ account or cache and keep all sentence-level data in ignored `runs/`.

```sh
python3 -m pip install -r requirements.txt -r src/forward/requirements.txt
python3 -m unittest discover -s tests -p 'test_*.py'
python3 src/translate.py --split devtest --manifest results/02-data/frozen-devtest.json \
  --model-revision f8d333a098d19b4fd9a8b18f94170487ad3f821d
python3 -m src.forward.score runs/devtest-1012.jsonl --stage devtest \
  --settings runs/devtest-1012.settings.json --manifest results/02-data/frozen-devtest.json
```

For the secondary routes, select the 100 ordered IDs from the already generated paired NLLB records.
Set the subset sidecar count to 100 and its manifest hash to the SHA-256 of
`results/02-data/expanded-devtest.json`. The same subset JSONL and sidecar serve as input to
`python3 -m src.forward.run_extra`. Pass the subset manifest to both `run_extra` and the scorer.
Use the pinned checkpoints below, in listed order for OPUS; set `--route` to the route being measured.

| System | Checkpoint revision(s) |
| --- | --- |
| M2M100 | `55c2e61bbf05dfb8d7abccdc3fae6fc8512fd636` |
| OPUS-MT | `be5007c9e9ab775de82c5d7409ae7d2b330190cc`, `f9d8f6cd9d95d2f8ce34943c1f6cfe610d3bbf92` |

## Follow-up on number preservation

[The dash and number experiment](number-preservation.md) compares the original forward routes with preprocessing and selective routing. It preserves the baseline files above. [Aggregate evidence](number-preservation.json) includes paired intervals and development controls.


## Ten-item development check

| Model | Route | Sentences | BLEU | chrF₂ | Empty outputs |
| --- | --- | ---: | ---: | ---: | ---: |
| NLLB-200 distilled 600M | Direct | 10 | 16.45 | 53.59 | 0 |
| NLLB-200 distilled 600M | English pivot | 10 | 13.10 | 43.36 | 0 |
| M2M100-418M | Direct | 10 | 2.98 | 12.03 | 0 |
| M2M100-418M | English pivot | 10 | 2.65 | 11.85 | 0 |
| OPUS-MT | English pivot | 10 | 1.49 | 15.85 | 0 |


Use the [frozen IDs](../02-data/frozen-devtest.json) to align the two hypotheses with the English intermediate. Keep all three texts private.
