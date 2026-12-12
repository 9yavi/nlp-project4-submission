# Expanded tagged LoRA · Uzbek → Kazakh

This experiment starts from the reviewed Task 02 implementation at `bfd71f2` and the original NLLB-200 distilled 600M checkpoint at `f8d333a098d19b4fd9a8b18f94170487ad3f821d`. It evaluates forward Direct `uzn_Latn` → `kaz_Cyrl` on the ordered 1,012 FLORES+ devtest IDs frozen in `93c653e`, at dataset revision `286d1e920e5ad8cf3a5bbbb5baac111d13d082de`. The earlier reverse and 39/112-pair adapter results remain in [the Task 02 report](README.md). [NLLB research model and CC BY-NC 4.0 terms](https://huggingface.co/facebook/nllb-200-distilled-600M/blob/f8d333a098d19b4fd9a8b18f94170487ad3f821d/README.md)

## Training rights and provenance

The required Sanatbek CSV was downloaded at revision `d13f750950ca7a5cf0f2931a6e315b0ea3fc30e3` and verified against SHA-256 `66c7d2ca0071392b1a18d6a4560512f39a204f33da1088dbacc8cce4bde4ccec`. The card gives no clear corpus-wide license. The paper identifies third-party books and news as well as volunteer translations of an Uzbek source collection. That collection's CC BY 4.0 statement carves out third-party ownership, and its one-sentence-per-line file carries no upstream reference per sentence. As a provenance check, normalized Uzbek text from 97,122 CSV rows matched the pinned source collection. Searching its overlap with a pinned Uzbek Wikipedia snapshot yielded 19 distinct normalized Uzbek sentences of at least five words. That Uzbek-only evidence cannot establish permission for both sides of 5,000 pairs from Sanatbek. The expanded experiment uses an independently licensed bilingual source. [Sanatbek card](https://huggingface.co/datasets/Sanatbek/uzbek-kazakh-parallel-corpora) · [Dataset article](https://pmc.ncbi.nlm.nih.gov/articles/PMC10904177/) · [Pinned Uzbek Corpus Sample](https://github.com/elmurod1202/Uzbek-Corpus-Sample/tree/6286141e04196c627d00df156a4004d1f0dc8b46) · [Pinned Wikimedia monolingual snapshot](https://huggingface.co/datasets/wikimedia/wikipedia/tree/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.uz)

The training and validation bitext comes from Wikimedia Foundation and Wikipedia contributors' published Content Translation records for Kazakh and Uzbek. OPUS aligned these records and distributed its `wikimedia` release `v20260327` under CC BY-SA 4.0, confirmed by the release metadata and the archive's bundled `LICENSE`. The archive SHA-256 is `eedf60fbced9310d609af1841ddf5dca28b1bbfc179afd2fec7dad0d8c1c40fc`. Changes consist of trimming outer whitespace, filtering, deduplicating and splitting the original aligned rows. The local split metadata tracks each selected row back to its 1-based OPUS alignment position. Cite Wikimedia and Jörg Tiedemann, *Parallel Data, Tools and Interfaces in OPUS* (LREC 2012). [OPUS release](https://opus.nlpl.eu/datasets/wikimedia?pair=en&sw=) · [Wikimedia Content Translation records](https://www.mediawiki.org/wiki/Content_translation/Published_translations) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)

## Preparation and checkpoint selection

The selector keeps aligned units of 4–80 normalized words per side, with a word-count ratio no higher than 2:1 and at least 90% expected-script letters on each side. It retains the first occurrence of each normalized Uzbek or Kazakh string. It screens against both FLORES+ splits in both languages using normalized exact equality, RapidFuzz ratio ≥90 and an additional check for exact embedded sentences of at least four words and near matches to punctuation-delimited segments. Seed 42 orders the eligible records before carving out 250 validation pairs. A separate exact and near screen against validation in both languages removes training candidates. The split is sentence-level. The Moses export does not supply article IDs, so the protocol makes no claim that training and validation come from different articles.

| Audit stage | Pairs |
| --- | ---: |
| Sanatbek CSV input rows | 121,138 |
| Sanatbek unique nonempty normalized pairs | 120,742 |
| Sanatbek exact normalized pair matches in the licensed OPUS release | 3 |
| OPUS Wikimedia aligned rows | 18,537 |
| OPUS rejected by length, script, and either-side deduplication | 3,133 / 1,513 / 145 |
| OPUS rejected by either-side FLORES+ exact, near, or embedded screening | 0 / 0 / 0 |
| OPUS validation | 250 |
| OPUS training candidates excluded for near matches to validation | 11 |
| Eligible training pool after reserving and screening against validation | 13,485 |
| Deterministic training sample | 5,000 |

The Sanatbek audit found zero normalized exact matches against the 997 dev and 1,012 devtest pairs in either language. The unique-pair count uses normalized pair deduplication and is a separately defined count from the maintainer's initial filtering. OPUS publishes aligned units from Content Translation, which may contain machine translation edited by contributors. Pair-level translation quality was not independently rated.

The run completed one pass through the 5,000-pair training split, starting from the original NLLB checkpoint. It used seed 42, FP16, a microbatch of 4 and 5-step gradient accumulation on the RTX 4060 Laptop GPU. The adapter trained 1,179,648 parameters with rank 8, alpha 16, dropout 0.05 and target modules `q_proj` and `v_proj`. The trainer used a learning rate of 0.0002 and 128-token input and target truncation. It recorded mean training loss 2.003457 and throughput of 5.543 samples per second over 903.03 seconds including model saving.

| Optimizer step | Held-out validation loss |
| ---: | ---: |
| 50 | 1.910211 |
| 100 | 1.818938 |
| 150 | 1.794673 |
| 200 | 1.786003 |
| 250 | 1.782876 |

The trainer selected checkpoint 250 by minimum validation loss. FLORES+ devtest enters only the final benchmark after checkpoint selection. The source has 18,537 raw aligned rows, below the optional 20,000-pair target before screening.

## Results on the frozen 1,012 IDs

| Forward Direct system | Sentences | BLEU | chrF | Empty outputs | Model load (s) | Generation (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original NLLB | 1,012 | 13.870266 | 48.331987 | 0 | 21.6750 | 258.9795 |
| NLLB with expanded LoRA | 1,012 | 14.775573 | 50.705572 | 0 | 18.6887 | 408.0773 |
| LoRA minus baseline | | +0.905307 | +2.373585 | | | |

SacreBLEU 2.6.0 reproduced both saved scores. Both runs used seed 42, batch size 8, four beams, at most 128 new tokens, deterministic decoding, and float32 CUDA inference on the original pinned NLLB checkpoint. The ordered IDs, sources, reference strings and dataset fingerprints match. The paired sentence bootstrap used 2,000 samples at seed 42. The 95% interval for the BLEU delta is [+0.332920, +1.512465], and the chrF interval is [+1.934874, +2.787314]. These intervals describe sentence-level sampling uncertainty for this fixed adapter and one training seed.

The [aggregate evidence](expanded-training.json) records source and split hashes, model and dataset revisions, all five checkpoint validation losses, timing definitions, BLEU and chrF signatures, prediction hashes, and the adapter weight hash. Text, predictions, weights and intermediate checkpoints are local.

## Reproduction

Set `FLORES_EXPORTS` to the authorized directory containing the pinned FLORES+ dev and devtest JSONL exports, `NLLB_LOCAL` to the verified local model snapshot and `INPUTS` to an existing directory outside the submission repository. Use Python 3.12 with CUDA PyTorch and the dependencies in `requirements.txt`, `src/reverse/requirements.txt` and `src/reverse/requirements-adapter.txt`. The commands create new local input splits, checkpoints and outputs. Generate the baseline only when the saved frozen baseline is unavailable.

```sh
REV=286d1e920e5ad8cf3a5bbbb5baac111d13d082de
CSV_REV=d13f750950ca7a5cf0f2931a6e315b0ea3fc30e3
OPUS_ARCHIVE_SHA1=70dde5b23d3db13bfff83686237811cd3d901c80
RIGHTS=https://creativecommons.org/licenses/by-sa/4.0/
curl -fL "https://huggingface.co/datasets/Sanatbek/uzbek-kazakh-parallel-corpora/resolve/$CSV_REV/parallel_data/uz_kz_full.csv" -o "$INPUTS/uz_kz_full.csv"
curl -fL https://object.pouta.csc.fi/OPUS-wikimedia/v20260327/moses/kk-uz.txt.zip -o "$INPUTS/wikimedia.zip"
python3 -m src.dataset.expanded --candidate-csv "$INPUTS/uz_kz_full.csv" --wikimedia-zip "$INPUTS/wikimedia.zip" \
  --data-dir "$FLORES_EXPORTS" --dataset-revision "$REV" --output "$INPUTS/splits"
python3 -m src.reverse.adapter --data-dir "$FLORES_EXPORTS" --dataset-revision "$REV" \
  --corpus OPUS/wikimedia-v20260327 --corpus-revision "$OPUS_ARCHIVE_SHA1" --license-evidence "$RIGHTS" \
  --uzbek "$INPUTS/splits/train.uz.txt" --kazakh "$INPUTS/splits/train.kk.txt" \
  --validation-uzbek "$INPUTS/splits/validation.uz.txt" --validation-kazakh "$INPUTS/splits/validation.kk.txt" \
  --eval-steps 50 --steps 250 --train-count 5000 --batch-size 4 --gradient-accumulation-steps 5 \
  --model-dir "$NLLB_LOCAL" --output checkpoints/task02-lora-expanded-wikimedia
python3 -m src.reverse.run --data-dir "$FLORES_EXPORTS" --dataset-revision "$REV" --direction forward --direct-only \
  --split devtest --limit 0 --batch-size 8 --device cuda --model-dir "$NLLB_LOCAL" \
  --output runs/reverse/adapter-forward-base.jsonl
python3 -m src.reverse.run --data-dir "$FLORES_EXPORTS" --dataset-revision "$REV" --direction forward --direct-only \
  --split devtest --limit 0 --batch-size 8 --device cuda --model-dir "$NLLB_LOCAL" \
  --adapter checkpoints/task02-lora-expanded-wikimedia --output runs/reverse/adapter-forward-expanded-wikimedia.jsonl
python3 -m src.reverse.compare_adapter runs/reverse/adapter-forward-base.jsonl \
  runs/reverse/adapter-forward-expanded-wikimedia.jsonl --bootstrap 2000
```

The trainer's corpus revision field carries an immutable archive SHA-1 for this OPUS release. The selector verifies the stronger SHA-256. The saved baseline may be reused. The comparison verifies both output hashes, identical sources and references in frozen ID order, and matching model, precision and decoding settings.

## Verification

- `python3 -m unittest discover -s tests -p 'test_*.py'` passed all 23 tests with the adapter dependencies. A dependency-free run passed 21 tests and skipped the two RapidFuzz-dependent tests, matching the setup used by the repository's offline workflow.
- The pinned M1/M2 integration export passed all 34 tests after adding the expanded selector and trainer changes.
- `python3 scripts/verify_submission.py` and the planning clone's `python3 scripts/check_repo.py --task 02` passed. The committed devtest manifest matches `93c653e` byte for byte with SHA-256 `f47b560a8ecc550a0b9f96cb29a5b25431511eb2e245988eaca5054913299d91`.
