# COE025 Project 4 submission guide

Team Wolves compares direct Northern Uzbek → Kazakh translation with the same NLLB model routed through English. See the [experiment protocol](docs/experiment-protocol.md), [run instructions](README.md), and [team contributions](CONTRIBUTIONS.md).

## Materials and current status

| Material | Location | Status |
| --- | --- | --- |
| Translation pipeline | [Setup and commands](README.md) | Both baseline directions completed |
| Offline fixture and tests | `tests/` | Synthetic checks and raw-to-clean training alignment checks |
| Held-out IDs and dataset revision | [Full manifest](results/02-data/frozen-devtest.json) and [subset](results/02-data/expanded-devtest.json) | Frozen in `93c653e` before evaluation |
| Forward metrics and run settings | [Forward](results/01-forward/README.md) | 1,012 baseline pairs and 100 matched examples |
| Reverse metrics and run settings | [Reverse](results/02-reverse/README.md) | 1,012 baseline pairs and 100 matched examples |
| Forward tagged adapter | [Report](results/02-reverse/expanded-training.md) and [aggregate evidence](results/02-reverse/expanded-training.json) | 5,000 Wikimedia training pairs, 250 validation, 1,012 test |
| Matched forward adaptation | [LoRA and decoder comparison](results/02-reverse/adaptation-comparison.md) | Both trained on 13,485 Wikimedia pairs and evaluated on 1,012 items |
| Forward number preservation | [Experiment](results/01-forward/number-preservation.md) | Exploratory follow-up on the same 1,012 items |
| Reverse and bidirectional adapters | [Comparison](results/02-reverse/bidirectional-comparison.md) | Separate and shared, both directions |
| Additional translation systems | [Full results](results/02-reverse/full-matrix.md) | 10,120 records on 1,012 distinct pairs |
| Training data | [Raw and cleaned](data/README.md) | Original archive and six verified split files |
| Three-round judging and bilingual calibration | `results/03-judging/` | Pending per-direction judgments, coverage, kappa and disagreements |
| Error cases and analysis | `results/04-errors/` | Safe 1,012-row bidirectional summaries and checked cases; bilingual review, prospective model runs and partner exchange pending |
| Final report and presentation | `results/final/report.md`, `presentation/` | Pending |
| Final evidence index | `results/final/manifest.json` | Pending the remaining artifacts |

The full baseline and trained adapter summaries are available. The final package still needs the outstanding evidence above. Keep the held-out translations and the blind A/B key private.

## Verify a clean clone

From the repository root with Python 3.12:

```sh
python3 scripts/verify_submission.py
python3 -m unittest discover -s tests -p 'test_*.py'
```

These checks work without GPU access or credentials. For model inference and data access, follow the README. The ten-item development run and offline fixture serve different purposes. Use the frozen held-out set for reportable scores.

## Final handoff

Reconcile the status table, authorship links and run records with the actual submitted artifacts. Report the original route comparison separately from adaptation and from the matched 100-item experiments. At submission time include `results/final/manifest.json`, a JSON object with these keys and paths relative to the repository root:

| Key | File it identifies |
| --- | --- |
| `dataset_manifest` | Frozen held-out IDs and resolved dataset revision |
| `metrics` | Actual paired corpus score summary with run provenance |
| `judgments` | Three-round judging summary and provenance |
| `calibration` | Independent bilingual comparison summary, counts and kappa |
| `error_analysis` | Specific translation cases and analysis |
| `report` | Final report |
| `presentation` | Presentation artifact |

Run `python3 scripts/verify_submission.py --final` before submission. It verifies that the declared files are present and nonempty. Reviewers separately verify their empirical contents and contributor attribution. If an experiment remains blocked, describe the blocker in the report and keep the missing result pending.
