# When does an English pivot help Northern Uzbek ↔ Kazakh translation?

**Team Wolves · COE025 · Project 4**
[Slides](../../presentation/Wolves.pdf) · [Repository overview](../../README.md) · [Evidence index](../../SUBMISSION.md) · [Protocol](../../docs/experiment-protocol.md)

## Main finding

On 1,012 aligned FLORES+ test pairs, direct NLLB achieved higher BLEU and chrF₂ in both directions. Changing the model changed the conclusion. Hy-MT3 improved substantially through English into Uzbek. For NLLB into Kazakh, training a separate LoRA adapter gave a larger BLEU gain than the gap between the two baseline routes.

## Design

We fixed the [FLORES+ IDs](../02-data/frozen-devtest.json) before evaluation, then swapped the aligned text columns to reverse the direction. The languages are Northern Uzbek in Latin script and Kazakh in Cyrillic. The 997 development pairs supported checks. Adaptation used [OPUS Wikimedia](../../data/README.md) with a separate 250-pair validation set. The held-out benchmark was reused across follow-ups, so exploratory changes need a new test set.

We compared a single NLLB-200 distilled 600M translation against two calls through English at the same checkpoint, four beams per step, seed 42 and a 128-token generation cap. Both routes used the same references. SacreBLEU reports corpus BLEU with 13a tokenization and chrF₂ with character orders up to six. We kept empty outputs in the denominator.

## Route choice

| Direction | Model | Direct BLEU | Pivot BLEU | Direct chrF₂ | Pivot chrF₂ |
| --- | --- | ---: | ---: | ---: | ---: |
| Uzbek → Kazakh | NLLB | 13.87 | 13.37 | 48.33 | 46.79 |
| Uzbek → Kazakh | Hy-MT3 | 13.41 | 12.54 | 48.96 | 48.28 |
| Uzbek → Kazakh | M2M100 | 0.57 | 0.48 | 10.82 | 10.83 |
| Kazakh → Uzbek | NLLB | 11.61 | 10.86 | 48.44 | 47.16 |
| Kazakh → Uzbek | Hy-MT3 | 7.36 | 9.20 | 34.07 | 47.04 |
| Kazakh → Uzbek | M2M100 | 0.52 | 0.56 | 8.36 | 12.09 |

The [forward](../01-forward/metrics.json) and [reverse](../02-reverse/metrics.json) baselines share the evaluation IDs with the [additional systems](../02-reverse/full-matrix.md). OPUS-MT ran only through English and scored 0.35 BLEU into Kazakh and 0.44 into Uzbek. One reverse OPUS output was empty. Hy-MT3 used greedy decoding and a script instruction. Between-model gaps therefore reflect the whole configuration. Comparisons within each model better isolate route choice.

A pivot also adds work. On the recorded reverse Hy-MT3 run, generation took 834.79 seconds through English versus 555.72 directly. The gain of 12.97 chrF₂ cost about 50% more generation time in this setup. Hardware and batching limit comparisons across runs.

## Adaptation

![Baseline and adapter scores in both directions](../../docs/figures/adaptation.svg)

The [matched forward comparison](../02-reverse/adaptation-comparison.md) used 13,485 training pairs. Separate LoRA reached 15.02 BLEU and 50.98 chrF₂. The paired BLEU difference from base was +1.15 with a 95% interval of +0.54 to +1.79. Updating the last two decoder blocks reached 13.87 and 48.41. The earlier [5,000-pair run](../02-reverse/expanded-training.md) scored 14.78 and 50.71. The interval for the larger run's BLEU gain over that run crossed zero, and training settings also changed.

[Shared LoRA](../02-reverse/bidirectional-comparison.md) trained on both orientations of the same pairs. Into Uzbek, shared LoRA scored 13.05 BLEU versus 12.97 for the separate model. The separate model led on chrF₂ by about 0.21. These small differences give no consistent winner across metrics.

## Preference and calibration

The [primary judge](../03-judging/protocol.md) compared anonymous candidates, repeated the task with positions swapped in a fresh session, then saw the reference. The 6,072 individual judgments cover 2,024 directional cases. The full run used the isolated workflow agent. Gemini API pilots are separate. Council and Jev have no live results here.

| Target | Direct | Pivot | Tie | Review | Direct among decisive votes | Comparable human labels | Cohen’s κ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Kazakh | 379 | 279 | 116 | 238 | 379/658 | 37/50 | 0.7752 |
| Uzbek | 419 | 267 | 104 | 222 | 419/686 | 42/50 | 0.7255 |

[Round summaries and counts](../03-judging/judgments.json) show 166 forward and 149 reverse position-swap disagreements after remapping. The [calibration record](../03-judging/calibration.json) reports one reviewer. After exclusions the reviewer and judge agreed on 32 of 37 and 36 of 42 cases. Eight of the eleven disagreements involved a tie. Excluding REVIEW can favor easier cases. Agreement on these small samples cannot establish general accuracy.

## Following a fact across the pivot

The [six case traces](../04-errors/README.md) illustrate different failures. The August 10 delivery in forward ID 571 disappeared in English. The UTC time in ID 230 survived English but disappeared in the final Kazakh translation. In reverse ID 0 both translations changed the animal and the judge consistently returned a tie. These cases illustrate mechanisms without estimating their frequency.

For the [digit experiment](../01-forward/number-preservation.md), 197 forward sources contained digits. A selective rule reduced digit mismatches from 19 to 11. On ID 100, replacing the dash before decoding restored a range that had become 1015. Matching digit sequences cannot establish whether a quantity refers to the right object.

In the [two original graph examples](../04-errors/prospective/README.md), a pronoun replaced Ali in Direct. The pivot retained the name. The book example shows how a spelling rule can change a relation score. These AI-assisted annotations still need bilingual verification.

## Recommendation and limits

Use direct NLLB as the baseline for this pair. Test LoRA when licensed parallel data is available. For Hy-MT3 into Uzbek, compare the accuracy gain against the extra decoding time. Before deployment, repeat on unseen domain text, add a second bilingual reviewer and check names, dates and quantities explicitly. Independent case review and partner exchange remain open.
