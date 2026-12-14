[Team Wolves](../README.md) / [Report](../results/final/report.md) / [Evidence index](../SUBMISSION.md)

# Wikimedia training data

We reserved **250 pairs for validation** and used **13,485 pairs for training** after screening for overlap. These files support the adaptation runs. [FLORES+](../results/02-data/README.md) supplies the evaluation sentences.

| Question | Evidence |
| --- | --- |
| Which pairs entered training? | [Original line numbers](clean/train.opus-lines.txt) |
| Which pairs selected checkpoints? | [Validation line numbers](clean/validation.opus-lines.txt) |
| How did the sample change? | [5,000-pair run](../results/02-reverse/expanded-training.md) and [full selection](../results/02-reverse/adaptation-comparison.md) |

## Source and reuse

[Original archive](raw/wikimedia.zip) · [Clean files](clean/) · [Processing and hashes](../results/02-reverse/adaptation-comparison.json)

The Wikimedia Foundation and Wikipedia contributors published these Content Translation records. OPUS aligned them in [Wikimedia v20260327, kk–uz](https://object.pouta.csc.fi/OPUS-wikimedia/v20260327/moses/kk-uz.txt.zip). See the upstream README and LICENSE inside the unchanged ZIP, [Wikimedia source information](https://www.mediawiki.org/wiki/Content_translation/Published_translations) and Jörg Tiedemann, *Parallel Data, Tools and Interfaces in OPUS* (LREC 2012). The original text and our filtered splits are distributed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The repository code license applies separately.

## Changes and alignment

We trimmed whitespace, normalized for comparison and filtered the 18,537 aligned units in order. Length and length ratio removed 3,133 pairs, script checks removed 1,513 and deduplication in either language removed 145. Full screening against the authorized FLORES+ dev and devtest texts removed zero additional rows. Seed 42 reserved 250 validation pairs. Eleven near matches to validation were excluded from training, leaving 13,485 pairs. The 5,000-pair pilot used the training prefix.

For each split, read the same line in the .uz.txt and .kk.txt files. The corresponding .opus-lines.txt file records its one-based alignment in the original archive. Swapping the texts for reverse translation creates no additional independent pairs. Contributor-edited machine translations may occur in Wikimedia.

## Rebuild from the repository root

With Python 3.12 and RapidFuzz 3.14.7, run:

```sh
python -m src.dataset.rebuild
python -m src.dataset.rebuild --output runs/regenerated-splits
```

The first command uses a temporary directory. The second saves a fresh copy and requires a new destination. Both compare all six files to the recorded hashes. This replay uses the original zero-removal benchmark audit. It cannot independently detect leakage on new inputs.

To repeat the complete screening, follow the [authorized export instructions](../results/02-data/README.md) and [candidate audit setup](../results/02-reverse/expanded-training.md). Set FLORES_EXPORTS and INPUTS to those external directories, then run:

```sh
python -m src.dataset.expanded --candidate-csv "$INPUTS/uz_kz_full.csv" \
  --wikimedia-zip data/raw/wikimedia.zip --data-dir "$FLORES_EXPORTS" \
  --dataset-revision 286d1e920e5ad8cf3a5bbbb5baac111d13d082de \
  --output "$INPUTS/rebuilt-full" --train-count 13485 --validation-count 250
```

The Sanatbek CSV was audited only. Its redistribution rights were unclear. FLORES+ is the held-out evaluation benchmark and is kept outside Git. The earlier Apertium exploratory runs have independent [source and license records](../results/02-reverse/README.md).
