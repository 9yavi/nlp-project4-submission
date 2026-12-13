# Optional Hy-MT3-1.8B comparison

Tencent Hy-MT3-1.8B is pinned at `3e6f986e50bc409f31168973183bf653b236174d`. The runner requires the published weights SHA-256 `60f9eeed302c887606f4fee9e96a3113b751123a5132651fdcfd39f2a82bf9f6`. [Pinned model card](https://huggingface.co/tencent/Hy-MT3-1.8B/tree/3e6f986e50bc409f31168973183bf653b236174d)

The protocol checks scripts on 10 FLORES+ dev pairs before evaluating the original matched 100 devtest IDs in both directions. Each route uses the same inputs and references as its direction's NLLB comparison. Direct uses one translation pass. English pivot uses two passes and keeps each English intermediate in the local JSONL. Empty outputs count as failures in the score. The script audit counts Latin-only, Cyrillic-only, mixed or other letters, outputs without letters, and empty outputs. Mixed-script outputs can contain valid names or abbreviations.

The first development prompt named the source and target and asked for the translation alone. On reverse Direct, six of ten outputs were Cyrillic-only, three contained mixed scripts, and one was Latin-only. I added an explicit target-script sentence based on that development result, before evaluating devtest. The final prompt is `Translate the following text from {source} into {target}. Write the translation in {script} script throughout, even if the source uses a different alphabet. Return only the translation.` followed by a blank line and the source. Endpoints are named “Northern Uzbek in Latin script”, “Kazakh in Cyrillic script” and “English”.

Hy-MT3 uses its chat template, BF16 CUDA, seed 42, greedy decoding, repetition penalty 1.05, and a 128-new-token cap. The NLLB comparison uses its original four-beam decoding. The comparison covers the configurations as run. Transformers reported extra RoPE configuration keys and ignored the sampling flags from the checkpoint's default generation configuration during greedy decoding.

## Matched devtest results

All four routes scored 100 examples and produced zero empty outputs. NLLB aggregates are from PR #2 for forward and PR #1 for reverse, with the same 100-ID manifest SHA-256. Runtime includes tokenization, generation and decoding. Pivot runtime includes both legs. The model loaded in 3.5588 seconds on an RTX 4060 Laptop GPU.

| Direction | Route | Hy-MT3 BLEU / chrF | NLLB BLEU / chrF | Hy-MT3 generation (s) | Hy-MT3 target-script exclusive |
| --- | --- | --- | --- | ---: | ---: |
| Uzbek → Kazakh | Direct | 12.800167 / 49.363084 | 12.670447 / 49.883635 | 114.1357 | 79/100 |
| Uzbek → Kazakh | English pivot | 12.406382 / 49.324710 | 12.606573 / 49.072331 | 220.2137 | 81/100 |
| Kazakh → Uzbek | Direct | 6.862218 / 32.093885 | 11.063399 / 49.556354 | 179.9807 | 36/100 |
| Kazakh → Uzbek | English pivot | 6.384021 / 45.454395 | 9.441855 / 48.007851 | 154.5819 | 98/100 |

With the revised prompt, reverse Direct remained problematic on dev and produced 16 Cyrillic-only and 48 mixed-script test outputs. The English pivot restored Latin-only output on 98 test items and improved reverse chrF from 32.093885 to 45.454395. NLLB retained the higher reverse BLEU and chrF on both routes. In the reverse pivot, three English intermediates contained only Cyrillic and three contained mixed letters. The [aggregate JSON](hymt3.json) includes the two development checks, exact metric signatures, model and output hashes, and per-route script counts. The local JSONL retains all intermediate English text.

## Reproduction

Use a separate environment with Transformers 5.6.0, CUDA-capable PyTorch and SacreBLEU 2.6.0. Set `FLORES_EXPORTS` to the authorized original exports and `HYMT_LOCAL` to the local pinned model snapshot. The destination must be a new directory under the ignored `runs/` path.

```sh
python3 -m src.reverse.hymt --data-dir "$FLORES_EXPORTS" --model-dir "$HYMT_LOCAL" \
  --batch-size 8 --allow-dev-script-failures --output runs/reverse/hymt3-script-prompt
```
