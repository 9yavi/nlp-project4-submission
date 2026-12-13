# NLP Project 4: Northern Uzbek ↔ Kazakh translation

See the [submission guide](SUBMISSION.md) for verification and deliverable status.

Team Wolves compares direct translation with translation through English for Northern Uzbek and Kazakh. A passenger reading a transit notice needs the place, time and route to survive translation. We use the general FLORES+ benchmark to compare routes and retain the English intermediate to trace errors. Within each direction, both routes use identical inputs, the same NLLB checkpoint and four beams per step.

| Setting | Value |
| --- | --- |
| Source | Northern Uzbek (`uzn_Latn`) |
| Target | Kazakh (`kaz_Cyrl`) |
| Pivot | English (`eng_Latn`) |
| Model | [NLLB-200 distilled 600M](https://huggingface.co/facebook/nllb-200-distilled-600M) |
| Dataset | [FLORES+](https://huggingface.co/datasets/openlanguagedata/flores_plus) |

## How we judge translation quality

Corpus BLEU measures word sequence overlap and penalizes very short output. It gives both routes the same benchmark, but an Uzbek or Kazakh suffix change can turn a whole word into a mismatch. chrF₂ gives partial credit for matching character sequences and weights recall more heavily. A higher score on either measure can still hide a missing time, place or negation. We keep the English intermediate to locate the first change. Blind three-round judgments and independent bilingual calibration are tracked separately in [the submission guide](SUBMISSION.md).

## Results on the frozen test set

Each row covers the same [1,012 aligned pairs](results/02-data/README.md). Compare scores within a direction. Higher is better on both 0–100 scales.

| Direction | System | BLEU | chrF₂ |
| --- | --- | ---: | ---: |
| Uzbek → Kazakh | NLLB Direct | 13.87 | 48.33 |
| Uzbek → Kazakh | NLLB via English | 13.37 | 46.79 |
| Uzbek → Kazakh | NLLB Direct + Wikimedia LoRA (5,000 pairs) | 14.78 | 50.71 |
| Uzbek → Kazakh | NLLB Direct + Wikimedia LoRA (13,485 pairs) | 15.02 | 50.98 |
| Uzbek → Kazakh | NLLB Direct + last two decoder blocks (13,485 pairs) | 13.87 | 48.41 |
| Uzbek → Kazakh | Shared LoRA | 14.87 | 50.74 |
| Kazakh → Uzbek | NLLB Direct | 11.61 | 48.44 |
| Kazakh → Uzbek | NLLB via English | 10.86 | 47.16 |
| Kazakh → Uzbek | Separate LoRA | 12.97 | 50.86 |
| Kazakh → Uzbek | Shared LoRA | 13.05 | 50.66 |

Direct scored higher than pivot in both directions. Separately, [the 5,000-pair LoRA run](results/02-reverse/expanded-training.md) improved forward Direct by 0.91 BLEU and 2.37 chrF points. The report includes paired intervals for this training seed. Human preference and judge agreement remain open.

- [Forward results](results/01-forward/README.md) and [reverse results](results/02-reverse/README.md) also compare NLLB, M2M100 and OPUS-MT on a matched 100-item subset. Those are pilot results. The [full comparison](results/02-reverse/full-matrix.md) covers ten model, route and direction combinations with 1,012 records each. It retains one empty reverse OPUS output.
- The [bidirectional LoRA experiment](results/02-reverse/bidirectional-comparison.md) uses the same training pairs in both directions. Reverse BLEU slightly favors the shared model while chrF₂ slightly favors the separate one. See the paired intervals before interpreting these small differences.
- The expanded run used OPUS Wikimedia v20260327 after the team could not establish licensing for the entire 121,138-row candidate CSV. Screening and a separate 250-pair validation split left 13,485 eligible training pairs, including the 5,000 used. The earlier 39- and 112-pair pilots used Apertium sources.
- The [13,485-pair comparison](results/02-reverse/adaptation-comparison.md) found a gain of 1.15 BLEU and 2.64 chrF over Direct for LoRA. Both intervals for the decoder-only change included zero. The earlier 5,000-pair run also differed in training precision and accumulation.
- The [number preservation experiment](results/01-forward/number-preservation.md) tests punctuation normalization and a numeric check on the original forward baseline. The two original routes remain the inputs for blind judging.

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

## Offline checks

From the repository root, run the offline checks. Some tests require the scoring or adapter dependencies listed in the linked run instructions.

```sh
python3 scripts/verify_submission.py
python3 -m unittest discover -s tests -p 'test_*.py'
```

The hand-written test fixture checks the translation output format. Use a benchmark run for reported evaluation scores.

## Repository guide

| Path | Purpose |
| --- | --- |
| README.md and [SUBMISSION.md](SUBMISSION.md) | Experiment overview, evidence index and submission checks |
| [CONTRIBUTIONS.md](CONTRIBUTIONS.md) and [contributions/](contributions/) | Author index and individual records |
| [data/](data/README.md) | Original OPUS ZIP, cleaned files, line numbers, attribution and replay instructions |
| [docs/](docs/experiment-protocol.md) | Frozen comparison and review protocol |
| [src/](src/) | Translation, dataset preparation, evaluation and training code |
| [results/](results/) | Per-task commands, manifests, settings and aggregate results |
| [tests/](tests/) | Offline tests, training file integrity and synthetic fixtures |
| [scripts/](scripts/) | Submission and local full-matrix validation |
| requirements.txt | Pinned forward environment |
| [LICENSE](LICENSE) | MIT for original Team Wolves code. The [Wikimedia data](data/README.md) retains CC BY-SA 4.0. Model weights and third-party benchmarks retain their own terms. |
| .github/workflows/checks.yml | Clean checkout and offline test commands |
| .gitignore and .gitattributes | Exclude private runs and preserve exact training file bytes |

## Reproduction environments

Use separate environments for the following runs. Keep the pinned model revisions in the linked reports. Seed 42 is the common baseline seed.

- Forward CPU and scoring use the root requirements. For metrics alone use `src/forward/requirements.txt`.
- For the recorded CUDA 12.8 environment install PyTorch 2.9.1+cu128 from the PyTorch cu128 wheel index first. Use `src/reverse/requirements-cuda.txt` instead of the root requirements, plus `src/reverse/requirements.txt` for OPUS and `src/reverse/requirements-adapter.txt` for training.
- Hy-MT3 uses a separate CUDA environment with `src/reverse/requirements-hymt.txt` for Transformers 5.6.0. Legacy pilot instructions describe their original runs. The pinned Sacremoses version is a reproduction choice where the historical patch version was unrecorded.
