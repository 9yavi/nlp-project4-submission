# Team Wolves review sheet

[Presentation](README.md) · [Speaker script](SPEAKER_SCRIPT.md) · [Questions](QUESTIONS.md)

**Main answer.** Start with direct NLLB for these languages. Test the English route for each model and direction. Check high-impact details separately.

## Baselines and other models

Each score uses the same 1,012 FLORES+ devtest IDs. We kept English as an intermediate language. OPUS-MT ran through English only. Higher scores indicate closer overlap with the reference.

| Target | Model | Direct BLEU | Via English BLEU | Direct chrF₂ | Via English chrF₂ |
| --- | --- | ---: | ---: | ---: | ---: |
| Kazakh | NLLB | 13.87 | 13.37 | 48.33 | 46.79 |
| Kazakh | Hy-MT3 | 13.41 | 12.54 | 48.96 | 48.28 |
| Kazakh | M2M100 | 0.57 | 0.48 | 10.82 | 10.83 |
| Kazakh | OPUS-MT | — | 0.35 | — | 16.02 |
| Uzbek | NLLB | 11.61 | 10.86 | 48.44 | 47.16 |
| Uzbek | Hy-MT3 | 7.36 | 9.20 | 34.07 | 47.04 |
| Uzbek | M2M100 | 0.52 | 0.56 | 8.36 | 12.09 |
| Uzbek | OPUS-MT | — | 0.44 | — | 19.68 |

Into Kazakh, baseline NLLB led on BLEU while direct Hy-MT3 led on chrF₂. Into Uzbek, Hy-MT3 gained 12.97 chrF₂ with English. Generation took about 835 seconds through English versus 556 seconds directly on that run. M2M100 also improved into Uzbek but remained well below NLLB. The ten extra model and route combinations yielded 10,120 predictions, including one retained empty OPUS output.

[Baseline metrics](../results/01-forward/metrics.json) · [Reverse metrics](../results/02-reverse/metrics.json) · [Ten extra comparisons and timings](../results/02-reverse/full-matrix.md)

## Adaptation

| Target | NLLB direct variant | BLEU | chrF₂ |
| --- | --- | ---: | ---: |
| Kazakh | Base | 13.87 | 48.33 |
| Kazakh | LoRA on 5,000 pairs | 14.78 | 50.71 |
| Kazakh | Last two decoder blocks | 13.87 | 48.41 |
| Kazakh | Separate LoRA | 15.02 | 50.98 |
| Kazakh | Shared LoRA | 14.87 | 50.74 |
| Uzbek | Base | 11.61 | 48.44 |
| Uzbek | Separate LoRA | 12.97 | 50.86 |
| Uzbek | Shared LoRA | 13.05 | 50.66 |

The main training set contains 13,485 distinct OPUS Wikimedia pairs. The shared adapter sees both directions, or 26,970 directed examples. We reserved 250 pairs for validation. The earlier 5,000-pair run also differed in training settings. Its comparison with 13,485 pairs cannot isolate the effect of dataset size.

[Corpus and screening](../data/README.md) · [5,000 pairs](../results/02-reverse/expanded-training.md) · [Matched training](../results/02-reverse/adaptation-comparison.md) · [Shared and separate](../results/02-reverse/bidirectional-comparison.md)

## How to read the judge numbers

The judge evaluated the original NLLB outputs. It made 1,012 × 2 × 3 = 6,072 round decisions and produced 2,024 final outcomes. Each target has 1,012 outcomes.

| Target | Direct | Via English | Tie | Review | Direct share among wins | Agreement | Cohen’s κ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Kazakh | 379 | 279 | 116 | 238 | 379/658 = 57.6% | 32/37 | 0.7752 |
| Uzbek | 419 | 267 | 104 | 222 | 419/686 = 61.1% | 36/42 | 0.7255 |

One reviewer rated 50 pairs in each direction. Removing cases marked for review left 37 comparable decisions into Kazakh and 42 into Uzbek. Ties count for agreement. The reviewer and judge agreed on 86.5% and 85.7% respectively. Eight of the 11 disagreements involved a tie. Cohen’s κ adjusts for chance agreement and uses each direction separately.

[Protocol](../results/03-judging/protocol.md) · [Three-round results](../results/03-judging/README.md) · [Agreement data](../results/03-judging/calibration.json)

## Examples to remember

| ID or source | What happened | Lesson |
| --- | --- | --- |
| Forward 230 | English kept 15:00 UTC. Both final translations kept 8:30 local time but omitted UTC. | The error in the pivot route occurred during the second step. |
| Forward 571 | The August 10 delivery disappeared in English. Direct kept it. | The first step can also lose a fact. |
| Forward 100 | Direct rendered 10–15 as 1015. Replacing the dash with a standard hyphen restored 10-15. | Test a small input change while holding the model fixed. |
| Original apple example | Direct replaced Ali with a pronoun. The pivot retained his name. | In a provisional graph annotation, Direct kept three of four relations and the pivot kept four. |

The selective number check reduced mismatches from 19 to 11 on 197 forward sources containing digits. Running dash normalization alone gave 12. The team developed this rule after looking at the baseline and needs fresh examples to test generalization. The two original graph examples still need bilingual review.

[Case analysis](../results/04-errors/README.md) · [Number controls](../results/01-forward/number-preservation.md) · [Fact graphs](../results/04-errors/prospective/README.md)
