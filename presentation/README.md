# Does English help Uzbek–Kazakh translation?

**Team Wolves · COE025 Project 4 · Six slides · Two minutes**

Direct NLLB scored higher in both directions. For Hy-MT3 translating into Uzbek, English raised chrF₂ from 34.07 to 47.04. We traced what happened to individual times, names and numbers to see what the scores missed.

[PowerPoint with speaker notes](Wolves.pptx) · [Slide PDF](Wolves.pdf) · [One-page script](SPEAKER_SCRIPT.pdf) · [Editable script](SPEAKER_SCRIPT.md)

## Presentation guide

The [review sheet](REVIEW_SHEET.md) contains the complete route comparisons and sample sizes. [Questions and answers](QUESTIONS.md) covers the method, disagreements and limits. The spoken track lasts about 1:53 at 96 words per minute. Each PowerPoint slide has its own timed paragraph and evidence paths.

| Start | Slide | What to notice | Source |
| --- | --- | --- | --- |
| 0:00 | The question | A travel notice illustrates why missing times matter. The benchmark covers general text. | [FLORES+ split](../results/02-data/README.md) |
| 0:14 | NLLB | Direct scores higher on both metrics in both directions. | [Forward](../results/01-forward/metrics.json) and [reverse](../results/02-reverse/metrics.json) |
| 0:35 | Other models | Hy-MT3 improves through English into Uzbek. | [Full comparison](../results/02-reverse/full-matrix.md) |
| 0:52 | Fine-tuning | Separate LoRA adds 1.15 BLEU into Kazakh. | [Training](../results/02-reverse/adaptation-comparison.md) and [adapters](../results/02-reverse/bidirectional-comparison.md) |
| 1:10 | Three rounds | Only decisive votes enter the win share. Human agreement uses a different denominator. | [Judge votes](../results/03-judging/judgments.json) and [calibration](../results/03-judging/calibration.json) |
| 1:31 | Error tracing | ID 230 loses the UTC time. ID 100 loses a dash. Two original examples test names and relationships. | [Cases](../results/04-errors/README.md), [digits](../results/01-forward/number-preservation.md) and [graphs](../results/04-errors/prospective/README.md) |

## Files and scope

The slides use editable PowerPoint charts and tables. The PDF preserves the layout for projection. The two delivery formats share the same six slides. The cover uses an AI-generated origami wolf illustration.

[Project report](../results/final/report.md) · [Evidence index](../SUBMISSION.md) · [Contributors](../CONTRIBUTIONS.md)
