# NLLB adaptation comparison · Uzbek → Kazakh

The comparison uses the original NLLB-200 distilled 600M checkpoint at `f8d333a098d19b4fd9a8b18f94170487ad3f821d`. Both runs start from this checkpoint independently. The comparison branch starts from submission commit `24b1152`, which includes the prior 5,000-pair LoRA merge `70ae359`.

## Training data and frozen benchmark

The training and validation source is OPUS Wikimedia `v20260327` under CC BY-SA 4.0. Its aligned text comes from Wikipedia contributors' published Content Translation records. The archive SHA-256 is `eedf60fbced9310d609af1841ddf5dca28b1bbfc179afd2fec7dad0d8c1c40fc`. The pinned Sanatbek CSV is an audit input. The [expanded LoRA report](expanded-training.md) documents the original rights and provenance review. [OPUS release](https://opus.nlpl.eu/datasets/wikimedia?pair=en&sw=) · [Content Translation records](https://www.mediawiki.org/wiki/Content_translation/Published_translations)

The existing selector leaves 13,746 aligned pairs after length, writing-system, either-language deduplication and FLORES+ screening. The audit found zero normalized exact, near, or embedded overlaps with the 997 FLORES+ dev and 1,012 devtest rows in Uzbek or Kazakh. The deterministic split at seed 42 reserves the original 250 validation pairs. The selector excludes 11 further pairs for near matches against validation and keeps the remaining 13,485 for training. The OPUS alignment IDs of the earlier 5,000-pair run are exactly the first 5,000 IDs of this split.

| Split file | SHA-256 |
| --- | --- |
| `train.uz.txt` | `a2910094621b759d0bb023a8eb78d9b9d793140246f154c3e58926fbfae648d1` |
| `train.kk.txt` | `f53a1c9b16825699cb99b18c81da943daa98e5c28a3f1fbd88aeb26ba801b74f` |
| `train.opus-lines.txt` | `a2fd45ffbeddee6fae6a1a11967a123ad4c03f010c496580d3828cc055cceabb` |
| `validation.uz.txt` | `798106bb0807bf247563d278a4e4c05f0dcff6b775a65d807f22657010b04bb2` |
| `validation.kk.txt` | `ee00485f3bb1dd58266b99399c76f30cd7e4a6ae98350eba94a35965f79b8709` |
| `validation.opus-lines.txt` | `6d4627854cd08e206be78dd7b3bf6e880f0307e7e6141cab49ad490522d0b464` |

The manifest remains at `93c653e` with SHA-256 `f47b560a8ecc550a0b9f96cb29a5b25431511eb2e245988eaca5054913299d91`. Evaluation uses the same ordered 1,012 `uzn_Latn` → `kaz_Cyrl` devtest pairs at FLORES+ revision `286d1e920e5ad8cf3a5bbbb5baac111d13d082de`. The checkpoint selection uses only OPUS validation loss. The prior evaluation on these devtest items measured NLLB Direct at 13.870266 BLEU and 48.331987 chrF, and 5,000-pair OPUS Wikimedia LoRA at 14.775573 BLEU and 50.705572 chrF. This is a reuse of that published test set.

## Matched training and evaluation

Each run follows the same shuffled order from the selector and consumes the split once. The effective batch is 20. The first 674 updates each consume 20 examples and the last consumes five. The training loop records the exact sequence of consumed alignment IDs as a hash. It validates every 135 updates and selects the checkpoint with the lowest token-mean validation loss. Microbatch losses are weighted by their target token counts, so the short final group receives its own token-mean update.

Both use AdamW, linear learning rate decay without warmup, gradient clipping at 1.0, 128-token source and target truncation, and BF16 autocast with FP32 parameter storage. LoRA uses rank 8, alpha 16, dropout 0.05, `q_proj` and `v_proj`, and learning rate 0.0002 with gradient checkpointing. Partial fine-tuning uses learning rate 0.00001 and enables gradients in decoder blocks 10 and 11 only. The encoder, embeddings, output projection, earlier decoder blocks and final decoder normalization stay frozen. The partial checkpoint contains the final two blocks, with exact names, shapes and dtypes verified on load. Both modes compare raw hashes of their frozen parameters and verify the selected checkpoint by comparing the token IDs from two validation inputs after loading from the original checkpoint in a fresh model.

Evaluation uses the saved model-independent manifest and identical forward Direct decoding in float32 on CUDA. It fixes seed 42, batch size 8, the forced Kazakh token, four beams, deterministic decoding and a 128-token generation limit. The comparison verifies identical saved inputs and references, prediction hashes, pinned dataset fingerprints and SacreBLEU signatures, and computes paired sentence bootstrap intervals using 2,000 draws at seed 42.

The 5,000-versus-13,485 comparison is within Wikimedia LoRA. The earlier run used FP16 and the Transformers trainer, while the new run uses BF16 and explicit token-weighted accumulation with the selector's order. Its observed change reflects these protocol differences as well as training-set size. Both comparisons use one training seed. OPUS supplies alignment line numbers, so the validation split is screened at the sentence level and may include articles also represented in training.

## Measured training

Both runs completed 675 optimizer updates on an NVIDIA GeForce RTX 4060 Laptop GPU. Each consumed all 13,485 examples, including the last five, and produced the expected ordered alignment hash. Both selected step 675. The hash of the frozen parameters matched before and after each run. For partial fine-tuning, the 52 tensors in decoder blocks 10 and 11 have a different final hash, and the selected checkpoint passed the cold-reload prediction check.

| Method | Trainable parameters | Validation loss at step 675 | Elapsed training and validation (s) | Examples/s | Peak CUDA allocated (GiB) | Peak CUDA reserved (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LoRA | 1,179,648 | 1.765042 | 1,380.9502 | 9.765 | 4.10 | 5.39 |
| Last two decoder blocks | 33,593,344 | 1.911035 | 1,293.1583 | 10.428 | 4.51 | 5.55 |

Partial fine-tuning's elapsed measurement includes a wall-clock gap of 896.6 seconds between logged updates 100 and 125. Both throughput figures use measured elapsed time and include validation and checkpoint writes. The interruption makes the measured throughput unsuitable for an uninterrupted speed comparison.

## Results on the frozen 1,012 IDs

| Forward Direct system | Sentences | BLEU | chrF | Empty outputs | Model load (s) | Generation (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original NLLB | 1,012 | 13.870266 | 48.331987 | 0 | 21.6750 | 258.9795 |
| Wikimedia LoRA, 5,000 pairs | 1,012 | 14.775573 | 50.705572 | 0 | 18.6887 | 408.0773 |
| Wikimedia LoRA, 13,485 pairs | 1,012 | 15.022793 | 50.975309 | 0 | 22.0930 | 306.1247 |
| Last two decoder blocks, 13,485 pairs | 1,012 | 13.872591 | 48.407038 | 0 | 16.5824 | 170.7536 |

| Matched difference | BLEU delta and 95% interval | chrF delta and 95% interval |
| --- | --- | --- |
| LoRA 13,485 minus original NLLB | +1.152527 [0.537914, 1.789271] | +2.643322 [2.214551, 3.049534] |
| Last two blocks minus original NLLB | +0.002325 [−0.423654, 0.409861] | +0.075051 [−0.286124, 0.412171] |
| Last two blocks minus LoRA 13,485 | −1.150202 [−1.798319, −0.534185] | −2.568271 [−3.022973, −2.127838] |
| LoRA 13,485 minus LoRA 5,000 | +0.247220 [−0.074014, 0.554683] | +0.269737 [0.025574, 0.502935] |

LoRA led both metrics for these runs. The partial model's intervals against the baseline include zero. The larger LoRA also scored higher than the 5,000-pair LoRA on both metrics, and the BLEU interval for that comparison includes zero. The intervals resample sentences for the fixed checkpoints. [Aggregate evidence with SacreBLEU 2.6.0 signatures, split and output hashes, and checkpoint details](adaptation-comparison.json)

## Verification

- The planning clone's `python3 scripts/check_repo.py --task 02` and the submission starter verifier passed.
- The integrated M1/M2 submission checkout passed all 37 tests with installed dependencies. The dependency-free check passed 33 and skipped four tests that require experiment packages. The tests include the selector, final short update, parameter freezing and checkpoint loading.
- Saved predictions were rescored against identical ordered IDs, sources and reference text. The aggregate audit verified each checkpoint hash, both published output hashes, dataset fingerprints, and all shared generation settings. The frozen manifest and original adaptation evidence match the starting commit.

## Reproduction

Use Python 3.12, CUDA PyTorch, the dependencies in `requirements.txt`, `src/reverse/requirements.txt`, and `src/reverse/requirements-adapter.txt`. Set `FLORES_EXPORTS` to the authorized pinned FLORES+ exports, `NLLB_LOCAL` to the verified original checkpoint, and `INPUTS` to the existing local source directory from the [prior reproduction instructions](expanded-training.md#reproduction). Use new checkpoint, split and run paths for a fresh reproduction.

```sh
REV=286d1e920e5ad8cf3a5bbbb5baac111d13d082de
SPLITS="$INPUTS/adaptation-13485"
LORA=checkpoints/task02-comparison-lora
PARTIAL=checkpoints/task02-comparison-partial
RUNS=runs/reverse
python3 -m src.dataset.expanded --candidate-csv "$INPUTS/uz_kz_full.csv" --wikimedia-zip "$INPUTS/wikimedia.zip" \
  --data-dir "$FLORES_EXPORTS" --dataset-revision "$REV" --output "$SPLITS" --train-count 13485 --validation-count 250
python3 -m src.reverse.adaptation --splits "$SPLITS" --model-dir "$NLLB_LOCAL" \
  --method lora --output "$LORA" --microbatch 4 --eval-steps 135
python3 -m src.reverse.adaptation --splits "$SPLITS" --model-dir "$NLLB_LOCAL" \
  --method partial --output "$PARTIAL" --microbatch 4 --eval-steps 135
LORA_SELECTED=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["checkpoint"])' "$LORA/selected.json")
PARTIAL_SELECTED=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["checkpoint"])' "$PARTIAL/selected.json")
python3 -m src.reverse.run --data-dir "$FLORES_EXPORTS" --dataset-revision "$REV" --direction forward --direct-only \
  --split devtest --limit 0 --batch-size 8 --device cuda --model-dir "$NLLB_LOCAL" \
  --adapter "$LORA/$LORA_SELECTED" --output "$RUNS/adaptation-comparison-lora.jsonl"
python3 -m src.reverse.run --data-dir "$FLORES_EXPORTS" --dataset-revision "$REV" --direction forward --direct-only \
  --split devtest --limit 0 --batch-size 8 --device cuda --model-dir "$NLLB_LOCAL" \
  --partial "$PARTIAL/$PARTIAL_SELECTED" --output "$RUNS/adaptation-comparison-partial.jsonl"
python3 -m src.reverse.compare_adaptation --splits "$SPLITS" --baseline "$RUNS/adapter-forward-base.jsonl" \
  --previous-lora "$RUNS/adapter-forward-expanded-wikimedia.jsonl" --lora "$RUNS/adaptation-comparison-lora.jsonl" \
  --partial "$RUNS/adaptation-comparison-partial.jsonl" --lora-training "$LORA" --partial-training "$PARTIAL" \
  --output "$INPUTS/adaptation-comparison.json" --bootstrap 2000
```

The saved Direct baseline and prior 5,000-pair forward output are inputs to the comparison. Their generation commands are in [expanded-training.md](expanded-training.md#reproduction). Raw input text, sentence-level predictions and checkpoint weights remain local.
