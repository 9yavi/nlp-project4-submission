# Task 02 reverse translation and tagged adapter

The reverse baseline uses Kazakh `kaz_Cyrl` → Northern Uzbek `uzn_Latn`. The pivot has two legs through `eng_Latn` and retains the intermediate. The baseline is `facebook/nllb-200-distilled-600M` at `f8d333a098d19b4fd9a8b18f94170487ad3f821d`. The experiment uses the [frozen Task 02 manifests](../02-data/README.md). Raw and generated text stay in local `runs/`; the sidecars contain ordered IDs, revisions, hashes, generation settings, model load time and generation time.

## Reproduction

Use Python 3.12, the project dependencies and `src/reverse/requirements.txt`. Use `src/reverse/requirements-adapter.txt` for the LoRA pilot. Measured NLLB runs use seed 42, beam size 4, maximum 128 new tokens, deterministic decoding, float32 and batch size 8, with PyTorch `2.9.1+cu128` on an RTX 4060 Laptop GPU. Set `FLORES_EXPORTS` to the verified local JSONL directory. The commands below use the pinned Hub snapshot. For an offline copy of the official baseline, add `--model-dir "$NLLB_LOCAL"`, which checks the pinned weights' SHA-256.

```sh
REV=286d1e920e5ad8cf3a5bbbb5baac111d13d082de
python3 -m src.reverse.run --data-dir "$FLORES_EXPORTS" --dataset-revision "$REV" --split dev --limit 10 --batch-size 8 --device cuda --output runs/reverse/nllb-dev-10.jsonl
python3 -m src.reverse.run --data-dir "$FLORES_EXPORTS" --dataset-revision "$REV" --split devtest --limit 0 --batch-size 8 --device cuda --output runs/reverse/nllb-devtest-1012.jsonl
```

For the secondary systems, use M1's reviewed source at `2b342b33a3d869965724dca1108bee61f553875d` in a separate checkout or export. Set `M1_DIR` to its root. The Task 02 wrapper calls M1's runner and scorer with `--direction reverse`, verifies identical ordered ID/source/reference triples, and recomputes NLLB scores on the same held-out 100-ID subset. M2M100 uses `kk` → `uz`, with `en` as pivot when applicable. OPUS-MT uses Turkic→English and English→Turkic with `>>uzb_Latn<<` on the second hop. The exact checkpoint revisions and configurations are declared in `src/reverse/expanded.py` and emitted in each run sidecar.

```sh
mkdir -p "$M1_DIR"
git archive 2b342b33a3d869965724dca1108bee61f553875d | tar -x -C "$M1_DIR"
python3 -m src.reverse.expanded --m1-dir "$M1_DIR" --baseline runs/reverse/nllb-dev-10.jsonl --stage dev --device cpu --output-dir runs/reverse/expanded-dev-10
python3 -m src.reverse.expanded --m1-dir "$M1_DIR" --baseline runs/reverse/nllb-devtest-1012.jsonl --stage devtest --device cuda --output-dir runs/reverse/expanded-devtest-100
```

Corpus BLEU uses SacreBLEU `13a` and exponential smoothing. chrF uses character order 6, word order 0 and beta 2. Scores are on the 0–100 scale. Empty model generations are retained and scored as empty. Exact metric signatures and timing are in the sidecars. Route timings include tokenization, generation and decoding; model loading is measured separately. The paired JSONL is suitable for Task 03 under an approved data-sharing arrangement. Reverse judging and independent bilingual calibration are pending and have no reported kappa.

The measured runs used Python 3.12.16 and SacreBLEU 2.6.0. NLLB was loaded from the verified local checkpoint. The M1 runner used a local Hugging Face cache via `HF_HUB_CACHE`, `HF_HUB_OFFLINE=1`, and `TRANSFORMERS_OFFLINE=1`. The CPU development run set `OMP_NUM_THREADS=2` and `MKL_NUM_THREADS=2`. NLLB's sidecar measures the paired comparison in one generation interval. M1 reports a separate load and generation interval for each secondary route.

## Observed NLLB results

| Split | Items | Route | BLEU | chrF | Empty outputs |
| --- | ---: | --- | ---: | ---: | ---: |
| `dev`, preliminary | 10 | Direct | 14.9330 | 47.8975 | 0 |
| `dev`, preliminary | 10 | English pivot | 18.6897 | 47.6746 | 0 |
| `devtest`, held out | 1,012 | Direct | 11.6149 | 48.4443 | 0 |
| `devtest`, held out | 1,012 | English pivot | 10.8617 | 47.1555 | 0 |

The full held-out run took 18.8392 seconds to load the model and 555.5059 seconds for generation (including encoding and decoding). Every pivot retained a nonempty intermediate. The planning validator accepted all 1,012 records, and M1's scorer reproduced both metric pairs to six decimals. Direct NLLB led on both held-out metrics. The 10-item development scores served as a preliminary pipeline check.

## Expanded comparison

| System and route | `dev` BLEU / chrF (10, preliminary) | `devtest` BLEU / chrF (100, matched) |
| --- | ---: | ---: |
| NLLB direct | 14.9330 / 47.8975 | 11.0634 / 49.5564 |
| NLLB English pivot | 18.6897 / 47.6746 | 9.4419 / 48.0079 |
| M2M100 direct | 4.6400 / 10.1746 | 0.4683 / 9.9279 |
| M2M100 English pivot | 4.2292 / 9.4471 | 0.5292 / 12.5341 |
| OPUS-MT English pivot | 1.2332 / 18.9172 | 0.2500 / 19.8062 |

All routes produced nonempty hypotheses. The two M2M100 routes each produced 100 outputs containing Latin letters and no Cyrillic letters. OPUS-MT produced 98 outputs with Latin and no Cyrillic letters and two with both. This character check provides script evidence. NLLB's 100-item scores were recomputed from the matching full-run outputs. Its timing describes the full run only. M1's GPU generation timings on 100 items were 134.7089 seconds for M2M100 direct, 443.9988 seconds for M2M100 pivot and 234.0318 seconds for OPUS-MT pivot. The subset scores compare the models on identical references. The 1,012-item NLLB scores above characterize the full held-out run.

[`metrics.json`](metrics.json) contains the shareable aggregate scores, exact metric signatures, run settings, revisions and checksums. The report was built from the saved runs. The output checksums, row counts, ordered IDs, matched references and empty-output counts were checked against those local artifacts before publishing the aggregate.

## Verification

```sh
python3 scripts/verify_submission.py
python3 -m unittest discover -s tests -p 'test_*.py'
python3 ../nlp-project4-mt/scripts/check_repo.py --translations runs/reverse/nllb-devtest-1012.jsonl
```

The submission starter check passed. The Task 02 checkout passed 13 unit tests. A local integration export combining M1's pinned source and Task 02 changes passed 24 tests. The group-level `python3 scripts/verify_submission.py --final` still requires `results/final/manifest.json` from the final submission package.

## Adapter

The tagged LoRA implementation is for the forward Uzbek→Kazakh direct comparison in the expanded matrix. It requires a pinned candidate corpus and documented training rights. It rejects length mismatches in the parallel files, filters normalized exact duplicates and corpus-to-benchmark exact or near matches in either language against both `dev` and `devtest`, using RapidFuzz ratio ≥90 for near matches. The training tokenizer verifies both language tags. The pilot records seed, sample and filter counts, hyperparameters, model and corpus revisions, input hashes and the frozen manifest version. Weights stay in ignored `checkpoints/`.

The pilot uses 39 human-translated Apertium story pairs that can be traced independently within the original candidate corpus. The dataset article identifies Apertium as one of its Stage 1 sources. The translation team's progress report identifies the story and adaptation, and its pinned repository ships a GPL-3.0 `COPYING` file. The full candidate corpus still has no stated corpus-wide license. This pilot keeps source text and adapter weights local. [Dataset article](https://pmc.ncbi.nlm.nih.gov/articles/PMC10904177/) · [Translation team's progress report](https://www.wiki.apertium.org/wiki/User:Kamush/GSoC2021ProgresReport) · [Apertium license](https://github.com/elmurod1202/apertium-kaz-uzb/blob/655fe68028d8560ec28f5ec37e6b5a660e704bc1/COPYING) · [Candidate dataset](https://huggingface.co/datasets/Sanatbek/uzbek-kazakh-parallel-corpora)

Fetch `parallel_data/Languages.uz-kz.uz` and `parallel_data/Languages.uz-kz.kz` from candidate revision `d13f750950ca7a5cf0f2931a6e315b0ea3fc30e3`. Fetch `texts/uzb-big.txt`, `texts/kaz-big.txt` and `COPYING` from Apertium revision `655fe68028d8560ec28f5ec37e6b5a660e704bc1`. Store the files by basename in `LORA_INPUTS` outside Git. The selector verifies the five Git blob hashes. It considers numbered Apertium story rows 204–250 and keeps only normalized bilingual pairs found in the aligned candidate release. Training uses the original text of those verified Apertium pairs. The overlap filter found zero exact or near matches with either FLORES+ split in either language, and retained all 39 pairs. Training completed 20 optimizer steps on the RTX 4060 Laptop GPU with a mean training loss of 1.936108.

```sh
python3 -m src.reverse.adapter --smoke-fixture --model-dir "$NLLB_LOCAL" --steps 1 --train-count 2 --output checkpoints/task02-synthetic-smoke-verified
python3 -m src.dataset.apertium_subset --inputs "$LORA_INPUTS" --output "$LORA_INPUTS/selected"
CORPUS_SHA=d13f750950ca7a5cf0f2931a6e315b0ea3fc30e3
RIGHTS_CITATION=https://github.com/elmurod1202/apertium-kaz-uzb/blob/655fe68028d8560ec28f5ec37e6b5a660e704bc1/COPYING
python3 -m src.reverse.adapter --data-dir "$FLORES_EXPORTS" --dataset-revision "$REV" --corpus-revision "$CORPUS_SHA" --license-evidence "$RIGHTS_CITATION" --uzbek "$LORA_INPUTS/selected/train.uz.txt" --kazakh "$LORA_INPUTS/selected/train.kk.txt" --model-dir "$NLLB_LOCAL" --steps 20 --train-count 39 --output checkpoints/task02-lora-apertium
python3 -m src.reverse.run --data-dir "$FLORES_EXPORTS" --dataset-revision "$REV" --direction forward --direct-only --split devtest --limit 0 --batch-size 8 --device cuda --model-dir "$NLLB_LOCAL" --output runs/reverse/adapter-forward-base.jsonl
python3 -m src.reverse.run --data-dir "$FLORES_EXPORTS" --dataset-revision "$REV" --direction forward --direct-only --split devtest --limit 0 --batch-size 8 --device cuda --model-dir "$NLLB_LOCAL" --adapter checkpoints/task02-lora-apertium --output runs/reverse/adapter-forward-apertium.jsonl
python3 -m src.reverse.compare_adapter runs/reverse/adapter-forward-base.jsonl runs/reverse/adapter-forward-apertium.jsonl
```

The earlier synthetic CUDA smoke used two checked-in fixture records and completed one optimizer step on 1,179,648 trainable LoRA parameters. It recorded a training loss of 1.455338 and no benchmark score. The initial smoke exposed a gradient checkpointing error with frozen embeddings. The successful retry used non-reentrant gradient checkpointing. The benchmark runner rejects fixture-trained adapters and requires a real adapter to name the same model, dataset and frozen manifest.

### Pilot results on forward FLORES+ devtest

| Direct Uzbek → Kazakh system | Items | BLEU | chrF | Empty outputs |
| --- | ---: | ---: | ---: | ---: |
| NLLB baseline | 1,012 | 13.870266 | 48.331987 | 0 |
| NLLB with Apertium LoRA | 1,012 | 13.897381 | 48.536184 | 0 |
| LoRA minus baseline | | +0.027115 | +0.204197 | |

The comparison independently re-scores both saved outputs and verifies identical ordered IDs, sources, references, checkpoint, precision and decoding settings. The measured gains are small. The pilot covers 39 training pairs from one story and one training seed. Tests after the adapter follow-up passed in the Task 02 checkout (15) and in the M1/M2 integration export (26).
