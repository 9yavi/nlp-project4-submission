# Northern Uzbek ↔ Kazakh
**Team Wolves · COE025 Natural Language Processing · Project 4**

[![Translation checks](https://github.com/9yavi/nlp-project4-submission/actions/workflows/checks.yml/badge.svg?branch=main)](https://github.com/9yavi/nlp-project4-submission/actions/workflows/checks.yml)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-23548c)](requirements.txt)
[![FLORES+](https://img.shields.io/badge/FLORES%2B-1%2C012_pairs-14786f)](results/02-data/frozen-devtest.json)

[Slides](presentation/Wolves.pdf) · [PowerPoint](presentation/Wolves.pptx) · [Presentation guide](presentation/README.md) · [Report](results/final/report.md) · [Verify results](SUBMISSION.md) · [Contributors](CONTRIBUTIONS.md)

**Should a translation pass through English?** Direct NLLB scored higher on BLEU and chrF₂ in both directions. With Hy-MT3 translating Kazakh into Uzbek, English raised chrF₂ from **34.07 to 47.04**. The best route depends on the model and direction.

![Direct and English-pivot scores for both NLLB directions and reverse Hy-MT3](docs/figures/routes.svg)

[Forward scores](results/01-forward/README.md) · [Reverse scores](results/02-reverse/README.md) · [All ten additional model and route combinations](results/02-reverse/full-matrix.md)

| NLLB direction | Direct BLEU | Via English BLEU | Direct chrF₂ | Via English chrF₂ |
| --- | ---: | ---: | ---: | ---: |
| Uzbek → Kazakh | **13.87** | 13.37 | **48.33** | 46.79 |
| Kazakh → Uzbek | **11.61** | 10.86 | **48.44** | 47.16 |

## One sentence, two routes

A missing dash turned **10–15** into **1015** on [item 100](results/01-forward/number-preservation.md). A whole-corpus score cannot tell us where a number or a date changed. We keep each English intermediate and compare the two outputs against the same reference.

```mermaid
flowchart TD
 A["1,012 aligned FLORES+ pairs"] --> B["Choose source and target direction"]
 B --> C["Direct translation"]
 B --> D["Translate into English"]
 D --> E["Translate English into target"]
 C --> F["Pair outputs by direction and ID"]
 E --> F
 F --> G["Corpus BLEU and chrF₂"]
 F --> H["Blind A/B, swap, then reveal reference"]
 D --> I["Trace changes across both hops"]
 F --> I
```

We used [Northern Uzbek in Latin script and Kazakh in Cyrillic](results/02-data/README.md). Both NLLB routes use the same 600M checkpoint, four beams per step and deterministic decoding. BLEU measures word-sequence overlap. chrF₂ measures character overlap and can give partial credit when suffixes differ.

## Which details survived?

| Frozen item | Direct | English step | Final pivot output |
| --- | --- | --- | --- |
| 571 · August 10 delivery | Retained | Lost | Lost |
| 230 · 15:00 UTC | Lost | Retained | Lost |
| 43 · 600 Mbit/s | Retained | Retained | Retained |

[Six case studies](results/04-errors/README.md) · [Two original fact graphs](results/04-errors/prospective/README.md) · [Digit recovery experiment](results/01-forward/number-preservation.md)

## Do the judges agree?

The [three-round evaluation](results/03-judging/README.md) compared the original NLLB routes. Direct won **379 of 658** decisive comparisons into Kazakh and **419 of 686** into Uzbek. The table keeps ties and unresolved outcomes visible.

| Target | Direct | Via English | Tie | Review | Direct share of decisive votes | Human–judge κ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Kazakh | 379 | 279 | 116 | 238 | 57.60% | 0.7752 on 37 |
| Northern Uzbek | 419 | 267 | 104 | 222 | 61.08% | 0.7255 on 42 |

One reviewer labeled 50 items per direction. Excluding REVIEW left 37 and 42 comparable decisions. [Calibration](results/03-judging/calibration.json) measures agreement on those subsets. It does not establish agreement between human reviewers.

## Can adaptation improve the direct route?

Separate LoRA raised forward BLEU by **1.15** over the original checkpoint. Into Uzbek the two adapters split the lead by metric. We trained on [OPUS Wikimedia](data/README.md) and evaluated on the same frozen FLORES+ pairs.

![Baseline, LoRA, shared adapter and partial fine-tuning scores](docs/figures/adaptation.svg)

[5,000 pairs](results/02-reverse/expanded-training.md) · [13,485 pairs and partial tuning](results/02-reverse/adaptation-comparison.md) · [Shared vs separate adapters](results/02-reverse/bidirectional-comparison.md)

## Check the evidence locally

```sh
python3 scripts/verify_submission.py --final
python3 -m unittest discover -s tests -p 'test_*.py'
```

The [final check](SUBMISSION.md) verifies the starter files and required evidence paths, including the report and slides. The tests cover the implementation. Reproducing the translations requires authorized FLORES+ access and the pinned models.

<details>
<summary>Environment, sample run and full evaluation</summary>

## Run the first ten development examples

Use Python 3.12. The [training archive and cleaned splits](data/README.md) can be verified offline with `python -m src.dataset.rebuild` after installing RapidFuzz 3.14.7. For evaluation, accept the dataset access conditions on the FLORES+ page, then sign in with a Hugging Face read token. Keep the token out of the repository.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
hf auth login
python src/translate.py
```

The script writes `runs/dev-10.jsonl`. Each record includes the source sentence, the Kazakh reference, both Kazakh translations, and the saved English intermediate. Run settings and dataset fingerprints are kept in `runs/dev-10.settings.json`.

The first run downloads the model and dataset. CPU is the default. For the full forward evaluation, use the frozen manifest and pinned checkpoint.

```sh
python src/translate.py --split devtest --manifest results/02-data/frozen-devtest.json --model-revision f8d333a098d19b4fd9a8b18f94170487ad3f821d
```

Follow the [forward scoring instructions](results/01-forward/README.md) and [reverse run instructions](results/02-reverse/README.md) for dependencies, settings and commands. Keep gated text, raw translations, credentials and trained weights outside Git.

## Verified development run

The ten-sentence `dev` run completed with four beams and seed 42. All ten records contain a source, reference, direct output, English intermediate, and pivot output. This run checks the pipeline before final evaluation on `devtest`.

## Reproduction environments

Use separate environments for the following runs. Keep the pinned model revisions in the linked reports. Seed 42 is the common baseline seed.

- Forward CPU and scoring use the root requirements. For metrics alone use `src/forward/requirements.txt`.
- For the recorded CUDA 12.8 environment install PyTorch 2.9.1+cu128 from the PyTorch cu128 wheel index first. Use `src/reverse/requirements-cuda.txt` instead of the root requirements, plus `src/reverse/requirements.txt` for OPUS and `src/reverse/requirements-adapter.txt` for training.
- Hy-MT3 uses a separate CUDA environment with `src/reverse/requirements-hymt.txt` for Transformers 5.6.0. Legacy pilot instructions describe their original runs. The pinned Sacremoses version is a reproduction choice where the historical patch version was unrecorded.

</details>

## Data and attribution

[Code license](LICENSE) · [Wikimedia attribution and split hashes](data/README.md) · [Experiment protocol](docs/experiment-protocol.md)

Keep gated FLORES+ text, raw benchmark outputs, blind mappings and reviewer worksheets outside version control. Model and corpus terms apply separately.
