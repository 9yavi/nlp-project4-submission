# Experiment protocol

## Research question

For Northern Uzbek (`uzn_Latn`) to Kazakh (`kaz_Cyrl`), how does translating directly compare with using English (`eng_Latn`) as a pivot? Transit and travel motivate checking place and person names, quantities, and time or route information. FLORES+ is a general benchmark. Analyze any separately curated travel examples as a separate set.

## Hold-out and translation

- Use FLORES+ `dev` for pipeline checks. Resolve the dataset revision, validate alignment by unique IDs, and commit the ordered `devtest` manifest to `results/02-data/frozen-devtest.json` before inspecting model outputs. Record exclusions, if any. Keep evaluation examples out of adapter training data.
- Run both routes on the same inputs with the same resolved `facebook/nllb-200-distilled-600M` revision, source and target language tags, four beams, a recorded seed, and the same decoding settings. The direct route makes one call. The pivot route makes two and retains the English intermediate. Save date, settings and item count.
- Report corpus BLEU and chrF against the same Kazakh references. Include evaluation library version, metric signatures, scale, missing-output handling, and count. Keep development scores separate from held-out results.

## Judging and interpretation

1. Declare the held-out judging sample, random seed, and final-label policy before collecting judgments. Round 1 exposes the source and blind A/B candidates. Round 2 uses a fresh session with A/B swapped. Round 3 includes the reference.
2. Record A/B, tie or review and a reason for each round. Store the candidate mapping separately from the prompt and decode to route labels before comparing votes. Flag conflicting votes and review responses for bilingual review.
3. Collect independent bilingual labels on the selected held-out examples. Keep model judgments and route labels hidden until the human responses are recorded. Report Cohen's kappa and matched count separately for each evaluated translation direction. Describe tie and review handling, undefined scores and disagreements.
4. Use the English intermediate and the source to identify where names, numeric facts or relationships changed. Distinguish examples that illustrate an error from claims about its frequency. Include cases and unresolved interpretation limits in the report and presentation.

## Inputs, outputs and status

A translation record contains the stable ID, source, target reference, direct output, English intermediate and pivot output. Use the same IDs in metrics and review artifacts. Keep restricted data, weights and credentials outside Git. The [submission guide](../SUBMISSION.md) tracks which outputs exist and how to verify them. The [full manifest](../results/02-data/frozen-devtest.json) and [matched subset](../results/02-data/expanded-devtest.json) were frozen in `93c653e`. Judge sampling and calibration are separate steps.

## Run and review records

- For each run record direction, split, IDs, checkpoint and dataset revisions, tags, forced target, decoding settings, seed, date, output hashes and the authorized location of the source, reference, candidates and intermediate.
- For each judgment keep a private record of direction, ID, source facts, prompt version, all three votes, hidden mappings, decoded choices, critical spans, independent human label and resolution. Preserve the original votes before resolving disagreements.
- For each direction report the decided fraction and review count alongside kappa on matched decisions. Count ties as decisions and reviews as abstentions. Explain exclusions and any undefined kappa. Include a success and a failure with a short gloss and evidence of the affected fact where sharing is permitted.
- For adaptation, compare against unadapted forward Direct on the same 1,012 IDs. Use validation loss for checkpoint selection. Record the training corpus separately from FLORES+ and disclose previous test comparisons.
