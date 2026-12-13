# When a dash disappears in translation

**Northern Uzbek → Kazakh · 12 December 2026 · Exploratory follow-up**

A range such as `10–15` came out as `1015` in the original NLLB Direct output (frozen ID 100). The tokenizer treated the en dash and em dash as unknown tokens. Replacing them with an ASCII hyphen before decoding produced `10-15`. The same change restored the tied score `6-6` (ID 228) and two ranges in one sentence (ID 830).

## What changed on the 1,012 frozen sentences?

The selective rule switched **eight** translations. Seven used a new Direct translation after dash normalization. One used the saved English pivot, which recovered a dropped 15 (ID 743). All eight then had the same ordered digit groups as the reference. Selection used only the source and candidates. The reference check came afterwards.

| Output | BLEU | chrF₂ | Digit mismatches / 197 | Mismatches on dash rows / 11 |
| --- | ---: | ---: | ---: | ---: |
| Original Direct | 13.8703 | 48.3320 | 19 | 7 |
| Original English pivot | 13.3690 | 46.7939 | 34 | 7 |
| Normalize both dash types before Direct | 14.1371 | 48.3468 | 12 | 0 |
| Normalize, then switch on digit counts alone | 14.1668 | 48.3646 | 9 | 0 |
| **Selective rule with unit and clock checks** | **14.1162** | **48.4029** | **11** | **0** |

BLEU and chrF₂ cover all 1,012 rows. The digit count compares the multiset of decimal digit groups on the 197 sources with digits. Eleven have a dash between digits. Among the other 815 sources, seven Direct outputs added digits. The selective rule retained those outputs for review. The original files, judge inputs and trained models are unchanged.

**Why keep 11 when the simpler rule gives 9?** Two extra switches (IDs 723 and 735) occurred because `km²` became `км2`. Counting digits alone treats the unit exponent as a new number. Even the human reference differs from source digit counts on 14 rows. Dates, fractions and numbers spelled out in words can all trigger a warning. A matching count can also miss a changed sign, relation or unit.

## How the rule works

1. Keep Direct if the ordered digit groups, selected symbols and clock times pass. Treat superscript ² and ³ after letters as their ordinary digits. Accept `08.30` for `08:30`.
2. For a failing source with digits, try the entire translation from the normalized input. If it still fails, accept the pivot only when both its English intermediate and final translation pass.
3. Otherwise retain Direct and flag it for inspection. The rule kept 987 Direct outputs without flags and 17 with flags. Ten flags came from sources with digits and seven from sources without digits. Nothing was deleted or silently replaced with reference text.

The selective rule had 8 mismatch-to-match changes and zero changes in the opposite direction. Its paired differences from Direct were **+0.246 BLEU** (95% interval +0.059 to +0.487) and **+0.071 chrF₂** (+0.011 to +0.149). These intervals resample sentences 2,000 times at seed 42. We investigated the rule after inspecting baseline outputs. The intervals describe this corpus and exclude uncertainty from rule design. No new bilingual judgments or claims of general translation accuracy follow from these checks.

## Matched controls

We scanned both splits and retranslated every source containing U+2013 or U+2014 twice, unchanged and with only those characters replaced. In the full test run, all 56 raw controls reproduced the published Direct strings. Normalization changed 54 translations. Unaffected rows used their saved outputs.

| Affected subset only | Unknown tokens before → after | Digit mismatches before → after | BLEU before → after | chrF₂ before → after |
| --- | ---: | ---: | ---: | ---: |
| Development, 75 of 997 | 79 → 0 | 7 → 2 among 23 numbered rows | 13.39 → 15.78 | 50.28 → 50.76 |
| Test, 56 of 1,012 | 61 → 0 | 7 → 0 among 16 numbered rows | 11.37 → 15.72 | 47.00 → 47.24 |

The development check covers dash preprocessing only. Full-split gains are smaller because most inputs have no affected character. The 262 control and normalized generations took about 288 seconds on CPU, excluding model load. No adapter training was needed.

## Reproduce

Use the [forward environment](README.md), Python 3.12, PyTorch 2.15.0, Transformers 4.57.6, SacreBLEU 2.6.0 and NumPy 2.5.5. Use the original authorized M1 paired JSONL and the pinned FLORES+ snapshot's `dev` directory containing `uzn_Latn.jsonl` and `kaz_Cyrl.jsonl`. The scripts verify the file hashes against the published baseline and frozen manifest. The NLLB runner uses CPU float32, four beams, forced Kazakh, batch 8, seed 42, deterministic decoding and 128 new tokens. Use fresh output paths.

```sh
python -m src.forward.dash_run "$M1_PAIRS" "$FLORES_DEV" runs/dash
python -m src.forward.number_audit "$M1_PAIRS" "$FLORES_DEV" runs/dash \
  --local-output runs/guarded.jsonl > runs/number-preservation.json
python -m unittest discover -s tests -p 'test_*.py'
```

[Aggregate results and hashes](number-preservation.json) · [Preprocessing](../../src/forward/dash_run.py) · [Selection rule](../../src/forward/number_guard.py) · [Scoring and controls](../../src/forward/number_audit.py)

Keep sentence-level outputs local. The original evaluation remains the required blind Direct versus pivot comparison.
