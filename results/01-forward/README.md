# Forward corpus scoring

Python 3.12 and SacreBLEU 2.6.0 are used by the scoring command.

```sh
python3 -m pip install -r src/forward/requirements.txt
python3 -m src.forward.score tests/fixtures/translations.jsonl --stage fixture
python3 -m src.forward.score runs/dev-10.jsonl --stage dev --settings runs/dev-10.settings.json
python3 -m unittest discover -s tests -p 'test_*.py'
```

The held-out generation command consumes M2's frozen manifest before loading the
model. It uses the manifest's pinned dataset revision and exact ordered IDs; it
cannot truncate the held-out set. Set `MODEL_REVISION` to the resolved immutable
NLLB checkpoint SHA and `N` to the number of frozen IDs.

```sh
python3 src/translate.py --split devtest \
  --manifest results/02-data/frozen-devtest.json --model-revision "$MODEL_REVISION"
python3 -m src.forward.score "runs/devtest-${N}.jsonl" --stage devtest \
  --settings "runs/devtest-${N}.settings.json" \
  --manifest results/02-data/frozen-devtest.json
```

The scorer checks the exact ordered IDs and dataset revision before scoring.
The generation settings include the frozen manifest hash. Paired translations use identical target references.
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
The pinned scoring command still needs a local run on the real development
output. The offline kit reports a passing synthetic fixture run.
The development sample serves as a pipeline check. Held-out evaluation awaits
the frozen manifest from M2.

## Offline verification status

The offline suite tests the manifest guard and the extra-route handoff. The
SacreBLEU regression test is skipped when the pinned package is unavailable.
The actual held-out run awaits M2's frozen manifest. Predictions are kept
under the ignored runs directory for authorized evaluators.

## Additional systems

Use the paired NLLB output as the source/reference input so any secondary route
scores the exact same IDs. Pin each checkpoint and pass one revision per model.
This example reuses the development data.

```sh
python3 -m src.forward.run_extra runs/dev-10.jsonl \
  --settings runs/dev-10.settings.json --system m2m100 --route direct \
  --revision 55c2e61bbf05dfb8d7abccdc3fae6fc8512fd636 \
  --output runs/m2m100-direct-dev-10.jsonl
python3 -m src.forward.score runs/m2m100-direct-dev-10.jsonl \
  --stage dev --route direct --settings runs/m2m100-direct-dev-10.settings.json
```

Use `--route pivot` to run M2M100 through English. Use `--system opus --route pivot`
with two `--revision` arguments, first for `Helsinki-NLP/opus-mt-trk-en` and then
for `Helsinki-NLP/opus-mt-en-trk`. The launcher records model-load and generation
times separately. Pivot output includes the English intermediate. For a held-out
run, pass the same M2 manifest to both the translation and scoring commands.

The secondary-route file format, settings, and handoff are covered by offline
tests. Real secondary-model runs require their pretrained checkpoints.
