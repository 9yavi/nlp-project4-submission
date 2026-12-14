[Team Wolves](../../README.md) / [Report](../../results/final/report.md) / [Evidence index](../../SUBMISSION.md)

# Kazakh → Northern Uzbek and adapter experiments

Direct NLLB led by **0.75 BLEU** and **1.29 chrF₂**. Hy-MT3 moved in the opposite direction. Its English route gained 1.85 BLEU and 12.97 chrF₂ over its own direct translation.

| Experiment | Main result |
| --- | --- |
| [Full model matrix](full-matrix.md) | All ten extra model and route combinations cover the full 1,012 pairs. |
| [Separate and shared LoRA](bidirectional-comparison.md) | Shared LoRA leads reverse BLEU at 13.05. Separate LoRA leads reverse chrF₂ at 50.86. |
| [Forward adaptation](adaptation-comparison.md) | LoRA outscored training the final two decoder blocks on the same pairs. |

![NLLB adaptation results](../../docs/figures/adaptation.svg)

## Baseline settings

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

## Pilot comparisons on 100 items

The [full extra-model matrix](full-matrix.md) reports all ten Direct and English-pivot cells on 1,012 frozen inputs per cell. The 100-item comparison below is the earlier pilot. [Aggregate evidence and confidence intervals](full-matrix.json)

| System and route | `dev` BLEU / chrF (10, preliminary) | `devtest` BLEU / chrF (100, matched) |
| --- | ---: | ---: |
| NLLB direct | 14.9330 / 47.8975 | 11.0634 / 49.5564 |
| NLLB English pivot | 18.6897 / 47.6746 | 9.4419 / 48.0079 |
| M2M100 direct | 4.6400 / 10.1746 | 0.4683 / 9.9279 |
| M2M100 English pivot | 4.2292 / 9.4471 | 0.5292 / 12.5341 |
| OPUS-MT English pivot | 1.2332 / 18.9172 | 0.2500 / 19.8062 |

All routes produced nonempty hypotheses. The two M2M100 routes each produced 100 outputs containing Latin letters and no Cyrillic letters. OPUS-MT produced 98 outputs with Latin and no Cyrillic letters and two with both. This character check provides script evidence. NLLB's 100-item scores were recomputed from the matching full-run outputs. Its timing describes the full run only. M1's GPU generation timings on 100 items were 134.7089 seconds for M2M100 direct, 443.9988 seconds for M2M100 pivot and 234.0318 seconds for OPUS-MT pivot. The subset scores compare the models on identical references. The 1,012-item NLLB scores above characterize the full held-out run.

[`metrics.json`](metrics.json) contains the shareable aggregate scores, signatures, settings, checkpoint revisions, timing, and checksums. The final audit recomputes SacreBLEU 2.6.0 from saved predictions against the pinned FLORES+ source and reference text. All tested output IDs, sources, and references matched in order. The 100 NLLB predictions exactly match the corresponding full-run records.

```sh
python3 -m src.reverse.audit --data-dir "$FLORES_EXPORTS" --runs-dir runs/reverse
```

The full NLLB direct output had Latin-only letters on 1,011 rows and mixed or other-script letters on one. The English-pivot output was Latin-only on all 1,012 rows. Each matched NLLB and M2M100 route was Latin-only on all 100 rows. OPUS-MT had 98 Latin-only and two mixed-script rows. Every pivot record contained a nonempty, Latin-only English intermediate. Script counting ignores modifier letters such as Uzbek apostrophes, and measures orthography independently of translation quality. There were zero empty final predictions. The 100-row design was retained for the secondary systems. The three measured single-item generation routes took 812.74 seconds for 100 items on the available RTX 4060 Laptop GPU, projecting about 2 hours 17 minutes on 1,012 items before loading and scoring. The primary NLLB result covers all 1,012 items.

### Local files and join keys

- The local M3/M4 input is `runs/reverse/nllb-devtest-1012.jsonl`, with the sidecar `runs/reverse/nllb-devtest-1012.settings.json`. The row schema is `id`, `source` (Kazakh), `reference` (Northern Uzbek), `direct`, `pivot_en`, and `pivot`. Join with the stable string `id` in the order of `results/02-data/frozen-devtest.json`, SHA-256 `f47b560a8ecc550a0b9f96cb29a5b25431511eb2e245988eaca5054913299d91`.
- The local matched M3/M4 inputs are `runs/reverse/expanded-devtest-100/{nllb-matched,m2m100-direct,m2m100-pivot,opus-pivot}.jsonl` and their corresponding `.settings.json` sidecars. Secondary outputs have `id`, `source`, `reference`, and `translation`; both secondary pivot outputs also contain `pivot_en`. The manifest SHA-256 is `e14aea8b1580fc5d7445e3e19c2d997593496b7a1cc65994b2a0763699424ee4`.
- Keep paired translations private. Consult [judging](../03-judging/README.md) and [error analysis](../04-errors/README.md) for public results.

## Verification

```sh
python3 scripts/verify_submission.py
python3 -m unittest discover -s tests -p 'test_*.py'
python3 - <<'PYTHON'
from hashlib import sha256
from pathlib import Path
data = Path('runs/reverse/nllb-devtest-1012.jsonl').read_bytes()
if sha256(data).hexdigest() != 'af20a898848dcf6e2295bce646482627ef6a9a18efa46e2ce4e08b4dc428d72a':
    raise SystemExit('Reverse output differs from the original baseline')
print('Verified original paired reverse output')
PYTHON
```

The submission starter check passed. The Task 02 checkout passed 13 unit tests. A local integration export combining M1's pinned source and Task 02 changes passed 24 tests. The group-level `python3 scripts/verify_submission.py --final` still requires `results/final/manifest.json` from the final submission package.

## Adapter

The [bidirectional comparison](bidirectional-comparison.md) evaluates Separate and Shared LoRA on the same 1,012 frozen IDs in each direction. See the [aggregate evidence](bidirectional-comparison.json) for paired intervals and reproducibility metadata.

The [13,485-pair comparison](adaptation-comparison.md) evaluates LoRA and the last two decoder blocks on the same training data and all 1,012 frozen forward IDs. Its [aggregate evidence](adaptation-comparison.json) includes paired intervals and checkpoint verification.

The December update and aggregate evidence are recorded in the [expanded LoRA report](expanded-training.md).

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

The comparison independently re-scores both saved outputs and verifies identical ordered IDs, sources, references, checkpoint, precision and decoding settings. The measured gains are small. The pilot covers 39 training pairs from one story and one training seed. Paired sentence bootstrap with 2,000 draws at seed 42 gave 95% intervals of [−0.098951, +0.164429] for the BLEU delta and [+0.065938, +0.355081] for the chrF delta. These intervals resample held-out sentences for the fixed fitted adapter.

### Larger adapter with independent validation

The candidate card still has no corpus-wide training license. Its article uses books, news, and multiple upstream sources. KazParC was also checked and covers Kazakh with English, Russian and Turkish. The direct Tatoeba `kk`–`uz` export reports 9 alignments for its latest indexed OPUS release. Apertium provides a larger traceable alternative. Its commit `6d2c13a736eb2725a066da3460c707ad579cd145` adds exactly 112 Kazakh/Uzbek pairs taken and translated from the Astana Kazakh Wikipedia article. Both numbered files and the repository license are pinned and verified. Wikimedia publishes text reuse terms and attribution requirements. Apertium supplies the translated files under its repository `COPYING`. The underlying article and the adaptation are attributed here. Source text and weights stay local. [Candidate card](https://huggingface.co/datasets/Sanatbek/uzbek-kazakh-parallel-corpora) · [Candidate article](https://pmc.ncbi.nlm.nih.gov/articles/PMC10904177/) · [KazParC](https://aclanthology.org/2024.lrec-main.842/) · [OPUS Tatoeba metadata](https://opus.nlpl.eu/opusapi/?source=kk&target=uz&corpus=Tatoeba&preprocessing=moses) · [Apertium source commit](https://github.com/elmurod1202/apertium-kaz-uzb/commit/6d2c13a736eb2725a066da3460c707ad579cd145) · [Astana article](https://kk.wikipedia.org/wiki/%D0%90%D1%81%D1%82%D0%B0%D0%BD%D0%B0) · [Wikimedia text-use terms](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use#7._Licensing_of_Content)

Training starts from the original pinned NLLB checkpoint. The 112 Wikipedia pairs form the training corpus and the 39 earlier story pairs form its separate validation corpus. Both splits undergo the same normalized pair deduplication and either-language exact/near screening against FLORES+ `dev` and `devtest`. An additional either-language comparison prevents train/validation overlap across the two source documents. Checkpoints at steps 10, 20, 30 and 40 are ranked by validation loss. FLORES+ devtest is used for the final matched comparison after that selection.

The screening retained all 112 training pairs and all 39 validation pairs. Both splits had zero empty or duplicate pairs and zero normalized exact or ≥90 RapidFuzz overlap with the union of FLORES+ `dev` and `devtest`, checked on either language. Zero training pairs were removed by the train/validation cross-check. At steps 10, 20, 30 and 40, validation losses were respectively 1.890522, 1.873439, 1.857224 and 1.850857. Checkpoint 40 was selected. The run used one seed and one article for training, with one separate story for validation.

Fetch `texts/uzb-big.txt`, `texts/kaz-big.txt` and `COPYING` at the pinned Wikipedia-pair commit into `WIKI_INPUTS` outside Git. The earlier story selection stays in `LORA_INPUTS/selected`. Reuse the frozen baseline generated above.

```sh
WIKI_SHA=6d2c13a736eb2725a066da3460c707ad579cd145
WIKI_RIGHTS="https://kk.wikipedia.org/wiki/Астана ; https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use#7._Licensing_of_Content ; https://github.com/elmurod1202/apertium-kaz-uzb/commit/$WIKI_SHA"
python3 -m src.dataset.apertium_wiki --inputs "$WIKI_INPUTS" --output "$WIKI_INPUTS/selected"
python3 -m src.reverse.adapter --data-dir "$FLORES_EXPORTS" --dataset-revision "$REV" --corpus elmurod1202/apertium-kaz-uzb --corpus-revision "$WIKI_SHA" --license-evidence "$WIKI_RIGHTS" --uzbek "$WIKI_INPUTS/selected/train.uz.txt" --kazakh "$WIKI_INPUTS/selected/train.kk.txt" --validation-uzbek "$LORA_INPUTS/selected/train.uz.txt" --validation-kazakh "$LORA_INPUTS/selected/train.kk.txt" --eval-steps 10 --steps 40 --train-count 112 --model-dir "$NLLB_LOCAL" --output checkpoints/task02-lora-apertium-wiki
python3 -m src.reverse.run --data-dir "$FLORES_EXPORTS" --dataset-revision "$REV" --direction forward --direct-only --split devtest --limit 0 --batch-size 8 --device cuda --model-dir "$NLLB_LOCAL" --adapter checkpoints/task02-lora-apertium-wiki --output runs/reverse/adapter-forward-apertium-wiki.jsonl
python3 -m src.reverse.compare_adapter runs/reverse/adapter-forward-base.jsonl runs/reverse/adapter-forward-apertium-wiki.jsonl --bootstrap 2000
```

| Matched forward direct system | Sentences | BLEU | chrF | Empty outputs |
| --- | ---: | ---: | ---: | ---: |
| NLLB baseline | 1,012 | 13.870266 | 48.331987 | 0 |
| NLLB with 112-pair LoRA | 1,012 | 14.010767 | 48.995931 | 0 |
| Larger LoRA minus baseline | | +0.140501 | +0.663944 | |

Paired sentence bootstrap at seed 42 with 2,000 draws gave 95% delta intervals of [−0.120426, +0.401497] for BLEU and [+0.408985, +0.918712] for chrF. The chrF interval is above zero. The BLEU interval includes zero. The intervals quantify sentence-level sampling variability for these fixed fitted models, and the training corpus covers one article. These intervals describe the earlier 112-pair pilot. The [larger training runs](adaptation-comparison.md) use Wikimedia data.
