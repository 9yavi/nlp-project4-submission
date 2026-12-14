[Team Wolves](../../README.md) / [Report](../../results/final/report.md) / [Evidence index](../../SUBMISSION.md)

# One test set for both translation directions

**Join on direction and string ID.** The same ID refers to an aligned pair. Reversing the translation swaps source and reference while keeping the ID fixed. Treat the two directions as paired observations of the same content.

| Use | File | Rows |
| --- | --- | ---: |
| Baselines, judging and adaptation evaluation | [Full manifest](frozen-devtest.json) | 1,012 |
| Early model checks only | [First 100 IDs](expanded-devtest.json) | 100 |

[Forward evaluation](../01-forward/README.md) · [Reverse evaluation](../02-reverse/README.md) · [Separate training corpus](../../data/README.md)

## Alignment and access

The source is [FLORES+ at revision `286d1e9`](https://huggingface.co/datasets/openlanguagedata/flores_plus/tree/286d1e920e5ad8cf3a5bbbb5baac111d13d082de), with configurations `uzn_Latn` (Northern Uzbek, Latin) and `kaz_Cyrl` (Kazakh, Cyrillic). Files were retrieved from the four pinned `dev/` and `devtest/` JSONL paths in an authorized Hugging Face browser session on 10 December 2026. Store the exports outside Git. The commands expect filenames `flores-<split>-<language>.jsonl`.

| Split | Rows per language | Unique IDs | ID sets and order | Purpose |
| --- | ---: | --- | --- | --- |
| `dev` | 997 | 997 | Match | Development runs and adapter decontamination |
| `devtest` | 1,012 | 1,012 | Match | Frozen held-out comparison and adapter decontamination |

The audit checks the row's split, language, script, nonempty reference text, row counts, uniqueness and matching ID sets. It joins the Kazakh export to Northern Uzbek by ID and keeps the Uzbek export order. The eligible selection includes all 1,012 validated `devtest` rows. There were no exclusions. Exact text overlap between `dev` and `devtest` after Unicode/case and punctuation normalization was zero in both languages. The full manifest records SHA-256 for the four local exports. Its first 100 recorded IDs form the matched expanded-model experimental subset.

- [`frozen-devtest.json`](frozen-devtest.json) is the shared full manifest for both directions. M1 and M3 can join on the string `id` within each direction. The reverse pipeline swaps the text columns and preserves this order.
- [`expanded-devtest.json`](expanded-devtest.json) identifies the matched subset and the SHA-256 of its parent manifest, expressed over LF bytes. Both files were committed at `93c653e` before inspecting any held-out model output. The only earlier translation evidence reviewed was development or a team-authored smoke sentence.
- Raw FLORES+ text, generated text and checkpoint files stay local. The repository contains stable IDs and aggregate metadata.

Run from the submission repository root using Python 3.12 and a local data directory with the four exports:

```sh
python3 -m src.dataset.prepare --fixture tests/fixtures/translations.jsonl
python3 -m src.dataset.prepare --data-dir "$FLORES_EXPORTS" --revision 286d1e920e5ad8cf3a5bbbb5baac111d13d082de
```

The fixture check passed on two synthetic records and exercises local validation only. The second command produced the genuine counts and overlap audit above. The initial freeze used the same command with `--freeze` once. Freeze mode refuses to overwrite the existing manifest.
