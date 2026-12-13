# Full extra-model evaluation in both directions

The evaluation uses the 1,012 original ordered FLORES+ devtest pairs at `286d1e920e5ad8cf3a5bbbb5baac111d13d082de`. The frozen manifest SHA-256 is `f47b560a8ecc550a0b9f96cb29a5b25431511eb2e245988eaca5054913299d91`. Inputs come from the original paired reverse NLLB artifact. Forward uses the swapped source and reference from each same ID. Paired comparisons use the SHA-verified original outputs from PR #2 for forward and PR #1 for reverse. No OPUS Wikimedia training or validation examples enter this evaluation. Earlier 100-item runs are preliminary and have separate files.

## Execution

- M2M100-418M uses the pilot's pinned revision, forced `uz`, `kk` and `en` tokens, four beams, seed 42, deterministic decoding and 128 maximum new tokens. English pivot runs the same model twice.
- OPUS-MT uses the two pinned pilot checkpoints via English, with `>>kaz_Cyrl<<` for Uzbek → Kazakh and `>>uzb_Latn<<` for Kazakh → Uzbek on the second hop.
- Hy-MT3-1.8B uses the pinned pilot, its chat template and the final prompt from [hymt3.md](hymt3.md), with the explicit target script instruction. It uses BF16, greedy decoding, repetition penalty 1.05 and 128 new tokens.
- Each family ran a 10-item development check per direction before its full evaluation. M2M100 and OPUS use CUDA FP32 with batched generation, an execution change from the one-item pilot. M2M100 started at batch 16, then resumed from verified batches with an execution limit of 8 after reserve memory exceeded dedicated GPU memory during the forward pivot. OPUS started at batch 16. Hy-MT3 retains batch 8. All full outputs were generated for this run. The raw English intermediates and generations stay local.
- Each batch has a local journal containing its ordered offset, validated predictions, configuration and prediction hashes, timing, peak memory and any smaller-batch retry. A restart validates every saved batch before resuming at the next ID.

## Results on all 1,012 frozen pairs per cell

The independent coverage check verified **10,120 final predictions** and **6,072 English intermediate fields** across ten cells. The reverse OPUS pivot produced one empty English intermediate and final output on the same item. Both fields were retained. All other cells produced a final output for every item.

| Direction | System and route | BLEU | chrF | Matched NLLB BLEU | Matched NLLB chrF | Generation time (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Uzbek → Kazakh | M2M100 Direct | 0.5730 | 10.8199 | 13.8703 | 48.3320 | 284.88 |
| Uzbek → Kazakh | M2M100 English pivot | 0.4758 | 10.8294 | 13.3690 | 46.7939 | 981.22 |
| Uzbek → Kazakh | OPUS-MT English pivot | 0.3546 | 16.0224 | 13.3690 | 46.7939 | 83.25 |
| Uzbek → Kazakh | Hy-MT3 Direct | 13.4087 | 48.9584 | 13.8703 | 48.3320 | 653.92 |
| Uzbek → Kazakh | Hy-MT3 English pivot | 12.5393 | 48.2750 | 13.3690 | 46.7939 | 913.44 |
| Kazakh → Uzbek | M2M100 Direct | 0.5211 | 8.3617 | 11.6149 | 48.4443 | 660.97 |
| Kazakh → Uzbek | M2M100 English pivot | 0.5551 | 12.0906 | 10.8617 | 47.1555 | 922.75 |
| Kazakh → Uzbek | OPUS-MT English pivot | 0.4380 | 19.6782 | 10.8617 | 47.1555 | 91.86 |
| Kazakh → Uzbek | Hy-MT3 Direct | 7.3558 | 34.0728 | 11.6149 | 48.4443 | 555.72 |
| Kazakh → Uzbek | Hy-MT3 English pivot | 9.2037 | 47.0383 | 10.8617 | 47.1555 | 834.79 |

Scores are corpus BLEU and chrF from SacreBLEU 2.6.0 across each full cell. The [aggregate JSON](full-matrix.json) contains model revisions and hashes, prompts, dates, exact metric signatures, timings, peak CUDA memory, output hashes, script counts, and paired 95% intervals for all ten differences against the original NLLB routes. The intervals use 2,000 draws at seed 42 and resample the same sentence indices per system pair. Generation times cover tokenization, decoding and both hops for pivot.

Hy-MT3 forward English pivot gained **1.4812 chrF** over NLLB, with a 95% paired interval of **[0.7169, 2.2091]**. Its BLEU difference was **−0.8296** with an interval of **[−1.6893, 0.0209]**. In reverse, Hy-MT3 English pivot scored **−1.6580 BLEU** relative to NLLB, with an interval of **[−2.3451, −0.9399]**. The reverse pivot chrF difference was **−0.1172** with an interval of **[−0.7831, 0.5429]**.

### Output scripts

Script counts consider Unicode uppercase, lowercase, titlecase and other letters. Latin-only and Cyrillic-only mean all counted letters belong to that script. Mixed means exactly Latin and Cyrillic are present. Other includes nonempty outputs with no counted letters or any additional script. Empty means blank after trimming. Counts total 1,012 per field.

On the full reverse set, Hy-MT3 Direct produced **477 Latin-only, 146 Cyrillic-only and 389 mixed** outputs. Within that route, descriptive chrF was 48.08 on Latin-only outputs, 0.53 on Cyrillic-only outputs and 28.31 on mixed outputs. These groups contain different items. The English pivot produced **1,003 Latin-only and nine mixed** final outputs. Its English intermediates included 28 Cyrillic-only and 18 mixed outputs. All were retained as generated, and the prompts were held fixed on devtest.

## Verification

- The team planning checkout at `a1ab9e8` passed seven tests and the Task 02 checker.
- Submission verification passed, including 46 unit tests. The dependency-free run passed 42 with four optional-dependency skips.
- The official full-matrix checker validated the ten ordered outputs against the original reverse JSONL. Independent scoring reproduced the committed JSON and all intervals byte for byte. The prior LoRA report, Hy-MT3 pilot and frozen manifests retain their original hashes.

## Reproduction

Use the original local checkpoints and the CUDA environment for the corresponding pilot. Hy-MT3 uses Transformers 5.6.0. The other families use the original Transformers 4.57.6 environment. The scorer uses SacreBLEU 2.6.0. Set `FLORES_EXPORTS` and `MODELS` to the approved local files, and `M1_FORWARD` to the SHA-verified decrypted PR #2 JSONL. The output path for prediction artifacts is fixed by split and direction. The first M2M100 command below was interrupted after saving 32 forward-pivot rows. The second command resumed at that verified offset with the smaller batch limit.

```sh
python -m src.reverse.full_matrix --family m2m100 --batch-size 16 --data-dir "$FLORES_EXPORTS" --models-dir "$MODELS"
python -m src.reverse.full_matrix --family m2m100 --batch-size 16 --execution-batch-limit 8 \
  --data-dir "$FLORES_EXPORTS" --models-dir "$MODELS"
python -m src.reverse.full_matrix --family opus --batch-size 16 --data-dir "$FLORES_EXPORTS" --models-dir "$MODELS"
python -m src.reverse.full_matrix --family hymt3 --batch-size 8 --data-dir "$FLORES_EXPORTS" --models-dir "$MODELS"
python ../nlp-project4-mt/scripts/check_full_matrix.py --manifest results/02-data/frozen-devtest.json \
  --baseline runs/reverse/nllb-devtest-1012.jsonl --runs runs/full-matrix
python -m src.reverse.score_full_matrix --forward-baseline "$M1_FORWARD" \
  --output results/02-reverse/full-matrix.json
python -m unittest discover -s tests -p 'test_*.py'
python scripts/verify_submission.py
```
