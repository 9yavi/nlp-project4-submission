# Forward corpus scoring

Python 3.12 and SacreBLEU 2.6.0 are used by the scoring command.

```sh
python3 -m pip install -r src/forward/requirements.txt
python3 -m src.forward.score tests/fixtures/translations.jsonl --stage fixture
python3 -m src.forward.score runs/dev-10.jsonl --stage dev --settings runs/dev-10.settings.json
python3 -m unittest discover -s tests -p 'test_*.py'
```

Score held-out output with `--stage devtest`, its settings sidecar, and
`--manifest results/02-data/frozen-devtest.json`. The scorer checks the exact
ordered IDs and dataset revision first. Record resolved checkpoint revisions in
the generation settings. Paired translations use identical target references.
BLEU uses its 13a tokenizer and exponential smoothing. chrF uses character
orders 1–6 and beta 2. Empty candidates remain in the corpus; the command
reports their count. Each output includes metric signatures and input hashes.

## Development preflight

The actual ten-item FLORES+ development run used NLLB-200 distilled 600M, four
beams, and seed 42. An independent offline calculation gave the following
preliminary scores on output SHA-256
`1e7f8cb4d757db6f6432f9f49479c6a7e2e13af0661515b9b6d00520b3fb9a4a`.

| Route | BLEU, independent Unicode tokenizer | chrF2, independent |
| --- | ---: | ---: |
| Direct | 17.47 | 53.59 |
| English pivot | 12.67 | 43.36 |

The preliminary BLEU tokenizer differs from SacreBLEU's 13a.
The pinned scoring command still needs a run with its package installed;
package retrieval was unavailable in the initial execution environment.
The development sample serves as a pipeline check. Held-out evaluation awaits
the frozen manifest from M2.
