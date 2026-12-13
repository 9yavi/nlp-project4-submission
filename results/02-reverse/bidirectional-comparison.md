# NLLB LoRA in both directions

This follow-up compares two direction-specific adapters with one shared adapter on the same frozen FLORES+ evaluation. It reuses the forward LoRA from [PR #4](https://github.com/9yavi/nlp-project4-submission/pull/4), the reverse Direct baseline from [PR #1](https://github.com/9yavi/nlp-project4-submission/pull/1), and the verified forward baseline evidence.

## Inputs and protocol

The six training, validation and alignment-ID files match the SHA-256 hashes published in [adaptation-comparison.json](adaptation-comparison.json). The files contain 13,485 distinct aligned pairs from OPUS Wikimedia `v20260327` under CC BY-SA 4.0, including the original 5,000. The preparation reserved the 250 validation pairs before creating directions. It screened both languages against FLORES+ dev and devtest, and removed 11 training candidates for near matches to validation. FLORES+ and the candidate Sanatbek CSV do not enter training.

Both new adapters independently load the original `facebook/nllb-200-distilled-600M` checkpoint at `f8d333a098d19b4fd9a8b18f94170487ad3f821d`. They freeze all base parameters and use the same seed 42, LoRA rank 8, alpha 16, dropout 0.05, `q_proj` and `v_proj` targets, and learning rate 0.0002 as PR #4. They use BF16 autocast with FP32 parameter storage, microbatch 4, effective batch 20, 128-token source and target limits, AdamW with linear decay and no warmup, and gradient clipping at 1.0. Microbatch loss is weighted by nonpadding target-token count.

| Adapter | Directed training examples | Updates | Final update | Checkpoint selection |
| --- | ---: | ---: | ---: | --- |
| Reverse | 13,485 Kazakh → Uzbek | 675 | 5 examples | Reverse token-mean validation loss at steps 135, 270, 405, 540 and 675 |
| Shared | 26,970 from 13,485 distinct pairs | 1,349 | 10 examples | Equal mean of two direction-specific token-mean losses at steps 270, 540, 810, 1,080 and 1,349 |

Shared training alternates forward and reverse for each alignment ID, using `uzn_Latn` → `kaz_Cyrl` and `kaz_Cyrl` → `uzn_Latn`. The reverse run is evaluated and saved first. Training logs include counts and the ordered directed-ID hash. A cold reload compares probe token hashes in each trained direction.

The first reverse attempt stopped before its first validation checkpoint. The measured reverse run restarted independently from the pinned base in a new checkpoint directory. Only the completed run contributes scores.

Both comparisons use the ordered 1,012 devtest IDs frozen at `93c653e` with SHA-256 `f47b560a8ecc550a0b9f96cb29a5b25431511eb2e245988eaca5054913299d91`. The published outputs already exposed these test results. Checkpoint selection uses OPUS validation, and each new run uses a single training seed. Direct inference uses the forced target tag, FP32 CUDA, seed 42, batch size 8, four beams, no sampling, and at most 128 new tokens. Paired intervals resample 1,012 sentences 2,000 times at seed 42.

## Measured training

Both adapters trained 1,179,648 parameters on an NVIDIA GeForce RTX 4060 Laptop GPU. The frozen parameter hashes match the pinned model used in PR #4 before and after training. Both runs covered every scheduled alignment ID in each direction, including the short final update. The selected checkpoints passed fresh reload checks for all supported directions.

| Adapter | Chosen step | Validation loss | Training and validation (s) | Examples/s | Peak allocated (GiB) | Peak reserved (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reverse | 675 | 1.580022 | 805.2317 | 16.7467 | 4.10 | 5.27 |
| Shared | 1,349 | 1.666461 | 1,687.6543 | 15.9808 | 4.10 | 6.06 |

Shared selection at step 1,349 used forward loss 1.765970 and reverse loss 1.566952. It uses roughly twice the total number of updates of a single separate adapter. Parameter sharing and total update budget both vary across the two protocols.

## Frozen test results

Each row covers all 1,012 IDs, with matching sources and references within each direction and zero empty outputs. Scores use SacreBLEU 2.6.0.

| Direction | System | BLEU | chrF |
| --- | --- | ---: | ---: |
| Uzbek → Kazakh | Direct | 13.870266 | 48.331987 |
| Uzbek → Kazakh | Separate LoRA | 15.022793 | 50.975309 |
| Uzbek → Kazakh | Shared LoRA | 14.865458 | 50.740341 |
| Kazakh → Uzbek | Direct | 11.614880 | 48.444286 |
| Kazakh → Uzbek | Separate LoRA | 12.973236 | 50.863852 |
| Kazakh → Uzbek | Shared LoRA | 13.051677 | 50.657392 |

| Direction and contrast | BLEU delta [95% interval] | chrF delta [95% interval] |
| --- | --- | --- |
| Forward, Separate − Direct | +1.152527 [0.537914, 1.789271] | +2.643322 [2.214551, 3.049534] |
| Forward, Shared − Direct | +0.995192 [0.407712, 1.608260] | +2.408354 [1.965514, 2.852618] |
| Forward, Shared − Separate | −0.157335 [−0.483560, 0.163065] | −0.234968 [−0.465895, −0.004536] |
| Reverse, Separate − Direct | +1.358356 [0.855994, 1.859310] | +2.419566 [1.992632, 2.871038] |
| Reverse, Shared − Direct | +1.436797 [0.908958, 1.942753] | +2.213106 [1.783691, 2.653118] |
| Reverse, Shared − Separate | +0.078441 [−0.167333, 0.345539] | −0.206460 [−0.425963, 0.021319] |

Both adapter approaches improved on Direct in each direction. Shared scored slightly lower than Separate on forward chrF. The paired intervals for the other three Shared-minus-Separate contrasts include zero. The intervals quantify sentence-level variation for these fixed trained checkpoints.

The exact PR #2 paired forward JSONL was available only in an encrypted handoff. Forward comparisons use the verified PR #4 CUDA Direct prediction file, whose aggregate BLEU and chrF reproduce PR #2. The paired intervals use that specific verified file. The [aggregate JSON](bidirectional-comparison.json) records all prediction hashes, model and split provenance, output scripts, runtime, validation history and metric signatures.

## Verification

The planning Task 02 and submission checks passed. The submission suite passed all 41 tests with experiment dependencies. The dependency-free suite passed 37 with four dependency-dependent skips. The shared decoding runs use the same selected checkpoint hash. Raw predictions and weights remain local. The optional Hy-MT experiment was deferred to keep the follow-up focused.

## Reproduction

Use the pinned model, split files, dependency versions and FLORES+ exports described in [adaptation-comparison.md](adaptation-comparison.md). Keep the splits, checkpoints and per-sentence outputs in authorized local storage. The comparison can verify the original forward paired file against PR #2's SHA-256 if its authorized decrypted copy is available. The alternate input is the previously verified PR #4 CUDA Direct file with PR #2's aggregate scores. The JSON records which input was used.

```sh
REV=286d1e920e5ad8cf3a5bbbb5baac111d13d082de
RUNS=runs/reverse
REVERSE=checkpoints/task02-bidirectional-reverse
SHARED=checkpoints/task02-bidirectional-shared
python3 -m src.reverse.adaptation --model-dir "$NLLB_LOCAL" --splits "$SPLITS" --method lora \
  --direction reverse --output "$REVERSE"
R=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["checkpoint"])' "$REVERSE/selected.json")
python3 -m src.reverse.run --model-dir "$NLLB_LOCAL" --data-dir "$FLORES_EXPORTS" --dataset-revision "$REV" \
  --direction reverse --direct-only --split devtest --limit 0 --batch-size 8 --device cuda \
  --adapter "$REVERSE/$R" --output "$RUNS/bidirectional-reverse-separate.jsonl"
python3 -m src.reverse.compare_bidirectional --data-dir "$FLORES_EXPORTS" --splits "$SPLITS" --runs-dir "$RUNS" \
  --reverse-training "$REVERSE" --output "$INPUTS/bidirectional-reverse-verified.json"
python3 -m src.reverse.adaptation --model-dir "$NLLB_LOCAL" --splits "$SPLITS" --method lora \
  --direction shared --output "$SHARED"
S=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["checkpoint"])' "$SHARED/selected.json")
for D in forward reverse; do
  python3 -m src.reverse.run --model-dir "$NLLB_LOCAL" --data-dir "$FLORES_EXPORTS" --dataset-revision "$REV" \
    --direction "$D" --direct-only --split devtest --limit 0 --batch-size 8 --device cuda \
    --adapter "$SHARED/$S" --output "$RUNS/bidirectional-$D-shared.jsonl"
done
python3 -m src.reverse.compare_bidirectional --data-dir "$FLORES_EXPORTS" --splits "$SPLITS" --runs-dir "$RUNS" \
  --reverse-training "$REVERSE" --shared-training "$SHARED" --output "$INPUTS/bidirectional-comparison.json"
```

With authorized access to the original PR #2 JSONL, append `--published-forward "$M1_FORWARD"` to the compare commands. No original run files are overwritten.
