# COE025 Project 4 submission guide

Team Wolves compares direct Northern Uzbek → Kazakh translation with the same NLLB model routed through English. See the [experiment protocol](docs/experiment-protocol.md), [run instructions](README.md), and [team contributions](CONTRIBUTIONS.md).

## Materials and current status

| Material | Location | Status |
| --- | --- | --- |
| Translation pipeline and setup | `src/translate.py`, `README.md` | Development run verified on ten items |
| Offline fixture and tests | `tests/` | Ready; the fixture is synthetic |
| Held-out IDs and dataset revision | `results/02-data/frozen-devtest.json` | Pending |
| Corpus scores and translation run provenance | `results/01-forward/` | Pending |
| Three-round judging and bilingual calibration | `results/03-judging/` | Pending |
| Error cases and analysis | `results/04-errors/` | Pending |
| Final report and presentation | `results/final/report.md`, `presentation/` | Pending |

## Verify a clean clone

From the repository root with Python 3.12:

```sh
python3 scripts/verify_submission.py
python3 -m unittest discover -s tests -p 'test_*.py'
```

These checks work without GPU access or credentials. For model inference and data access, follow the README. The ten-item development run and offline fixture serve different purposes. Use the frozen held-out set for reportable scores.

## Final handoff

Update the status table and contribution links as materials land. At submission time include `results/final/manifest.json`, a JSON object with these keys and paths relative to the repository root:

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
