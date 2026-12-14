# Team Wolves · submission index

[Overview](README.md) · [Report](results/final/report.md) · [Manifest](results/final/manifest.json) · [Authorship](CONTRIBUTIONS.md)

**Presentation pending.** The team reserved [presentation/](presentation/) for the PowerPoint and speaker script. The manifest keeps `presentation` null until the deck is available.

## Evidence by experiment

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
| Three-round judging | [Counts and provenance](results/03-judging/README.md) | 6,072 round decisions and one reviewer, 50 items per direction |
| Error analysis | [Trace and vote comparison](results/04-errors/README.md) | Six cases matched, independent case review pending |
| Prospective graphs | [Outputs and scores](results/04-errors/prospective/README.md) | Two original examples with provisional AI annotation |
| Report | [Comparisons and limitations](results/final/report.md) | Includes route, model, calibration and timing comparisons |

## Verification

```sh
python3 scripts/verify_submission.py
python3 -m unittest discover -s tests -p 'test_*.py'
```

After adding the PowerPoint and script, set the manifest's `presentation` value to the deck path and run `python3 scripts/verify_submission.py --final`. The check requires a nonempty file and currently stops at the missing presentation.

The Council and Jev modules have offline tests only. No partner exchange is reported. Keep gated text, blind keys and individual reviewer worksheets private.
