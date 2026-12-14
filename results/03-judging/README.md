[Team Wolves](../../README.md) / [Report](../../results/final/report.md) / [Evidence index](../../SUBMISSION.md)

# How often did judges prefer direct translation?

Direct won **57.60%** of decisive comparisons into Kazakh and **61.08%** into Uzbek. Each of 1,012 pairs received three judgments in each direction, giving 6,072 round-level decisions. Ties and REVIEW stay in the outcome counts.

![Distribution of final route decisions](figures/01_final_route_comparison.png)

## How to read a vote

1. The judge compared two anonymous candidates against the source.
2. A fresh session saw the candidates in the opposite order. We mapped the votes back to the original routes.
3. The judge saw the reference. A change after that reveal can signal an ambiguity worth inspecting.

The [six selected cases](../04-errors/judge-cases.json) show why a vote alone cannot certify a fact. On reverse item 0 the judge chose a tie in every round even though both translations changed the animal.

## Scope of the evidence

The full run used `isolated-workflow-agent (flash)`. The separate Gemini API pilot covered ten items per direction and a forward checkpoint covered 251 items. Their overlap with the primary decisions gave κ = 0.9223 on 97 forward cases and 1.0 on just five reverse cases. Five observations give little evidence about general agreement. Council and Jev have offline tests only.

One reviewer supplied 50 labels per direction. Removing REVIEW left **37 forward** and **42 reverse** comparisons. The calibration below describes this subset only. Inter-reviewer agreement remains unknown.

## Files and protocols

| Deliverable | Public Artifact | Status |
| --- | --- | --- |
| Versioned evaluation protocol | [`protocol.md`](protocol.md) | Complete (`m3-three-round-isolated-v1`) |
| Full 3-round blind AI judgments (Forward & Reverse) | [`judgments.json`](judgments.json) | **Complete (`1,012/1,012` Forward + `1,012/1,012` Reverse = `6,072` judgments)** |
| Independent bilingual human calibration & Cohen's Kappa | [`calibration.json`](calibration.json) | [37 forward and 42 reverse comparisons](calibration.json) |
| External Gemini 3.5 Flash-Lite API pilots (10/dir) | [`pilot-judgments.json`](pilot-judgments.json) | Complete (`60/60` API calls, \$0.0390 ref. cost) |
| External Gemini 3.5 Flash-Lite API Forward checkpoint | [`preliminary-forward-251.json`](preliminary-forward-251.json) | Preserved separately (`251/1,012` items, `753` calls; cross-judge $\kappa = 0.922$) |
| M4 error-analysis handoff (safe ID-only + focus cases) | [`handoff/m4-error-handoff.json`](handoff/m4-error-handoff.json) | Complete (includes Forward `0, 43, 230, 571` & Reverse `0, 23`) |
| M5 presentation summary & charts (PNG + SVG) | [`handoff/m5-presentation-summary.md`](handoff/m5-presentation-summary.md) & [`figures/`](figures/) | Complete (`4` presentation figures in PNG & SVG) |
| Blind reviewer handout & coordinator protocol | [`REVIEWER-INSTRUCTIONS.md`](REVIEWER-INSTRUCTIONS.md), [`human-evaluation-protocol.md`](human-evaluation-protocol.md) | Complete |
| Council of Judges (Bonus) | [`council.json`](council.json) | Implemented & offline-verified; awaiting external multi-provider API keys |
| Jev / TypeSafe AI (Bonus) | [`jev.json`](jev.json) | Implemented & offline-verified; awaiting `TYPESAFE_API_KEY` |

---

## Outcomes on the frozen test set

### A. Per-Round & Final Decoded Distributions (Primary Policy: `conservative_default`)

| Direction | Round / Stage | `direct` | `pivot` | `TIE` | `REVIEW` | Coverage (`decided / 1,012`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Forward** (`uzn_Latn → kaz_Cyrl`) | Round 1 (Blind) | 458 | 340 | 214 | 0 | 100.0% |
| **Forward** (`uzn_Latn → kaz_Cyrl`) | Round 2 (Blind, Swapped) | 453 | 346 | 213 | 0 | 100.0% |
| **Forward** (`uzn_Latn → kaz_Cyrl`) | Round 3 (Reference-Aware) | 441 | 338 | 233 | 0 | 100.0% |
| **Forward** (`uzn_Latn → kaz_Cyrl`) | **Final (`conservative_default` / `strict`)** | **379** | **279** | **116** | **238** | **76.48%** (`774/1,012`) |
| **Reverse** (`kaz_Cyrl → uzn_Latn`) | Round 1 (Blind) | 495 | 317 | 200 | 0 | 100.0% |
| **Reverse** (`kaz_Cyrl → uzn_Latn`) | Round 2 (Blind, Swapped) | 476 | 325 | 211 | 0 | 100.0% |
| **Reverse** (`kaz_Cyrl → uzn_Latn`) | Round 3 (Reference-Aware) | 480 | 329 | 202 | 1 | 99.9% |
| **Reverse** (`kaz_Cyrl → uzn_Latn`) | **Final (`conservative_default`)** | **419** | **267** | **104** | **222** | **78.06%** (`790/1,012`) |
| **Reverse** (`kaz_Cyrl → uzn_Latn`) | Sensitivity (`strict_consensus`) | 418 | 267 | 104 | 223 | 77.96% (`789/1,012`) |

### B. Route Preference, Statistical Tests, Position Bias & Reference Influence

| Metric | Forward (`uzn_Latn → kaz_Cyrl`) | Reverse (`kaz_Cyrl → uzn_Latn`) |
| --- | ---: | ---: |
| Direct share of decisive Direct vs. Pivot | **57.60%** (`379 / 658`) | **61.08%** (`419 / 686`) |
| 95% Wilson CI on Direct share | `[53.79%, 61.32%]` | `[57.38%, 64.66%]` |
| Exact two-sided binomial sign test (`Direct` vs. `Pivot`) | **`p = 0.00011`** | **`p = 1.0 × 10⁻⁸`** |
| R1 vs. R2 decoded agreement (position consistency) | **83.60%** (`846 / 1,012`) | **85.28%** (`863 / 1,012`) |
| Position-swap conflict rate | 16.40% (`166 / 1,012`) | 14.72% (`149 / 1,012`) |
| Same-slot position bias (`A→A` or `B→B`) | **2.27%** (`23`: `18` A, `5` B) | **1.58%** (`16`: `12` A, `4` B) |
| Blind Slot A vs. Slot B share (R1+R2) | 52.29% vs. 47.71% | 52.57% vs. 47.43% |
| R3 changed blind consensus | **7.11%** (`72 / 1,012`) | **7.31%** (`74 / 1,012`) |
| Human review queue size (flagged items) | 239 (`23.6%`) | 223 (`22.0%`) |

The review queue tracks flags raised at any round, including cases with a final decision. Its size can therefore exceed the final REVIEW count.

### C. Independent Bilingual Human Calibration (`reviewer_1`, 50 Items Per Direction)

`TIE` is counted as a valid decision; `REVIEW` is excluded as an abstention. Inter-reviewer Kappa is not applicable (one independent bilingual reviewer `reviewer_1` per direction).

| Direction | Overlapping IDs | Matched Decisions | Excluded `REVIEW` | Observed Agreement ($p_o$) | Expected Agreement ($p_e$) | Cohen's Kappa ($\kappa$) | Disagreements |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Forward** (`uzn_Latn → kaz_Cyrl`) | 50 | **37** | 13 | **0.8649** (`32 / 37`) | 0.3988 | **`0.7752`** | 5 (`1` Direct/Pivot flip, `4` vs. TIE) |
| **Reverse** (`kaz_Cyrl → uzn_Latn`) | 50 | **42** | 8 | **0.8571** (`36 / 42`) | 0.4796 | **`0.7255`** | 6 (`2` Direct/Pivot flips, `4` vs. TIE) |

---

## Reproduce the offline checks

- **Frozen manifest:** [`results/02-data/frozen-devtest.json`](../02-data/frozen-devtest.json) (LF SHA-256 `f47b560a8ecc550a0b9f96cb29a5b25431511eb2e245988eaca5054913299d91`, FLORES+ `286d1e920e5ad8cf3a5bbbb5baac111d13d082de`).
- **Private data isolation:** Source/reference texts, candidate translations, `pivot_en`, blind keys, opaque mappings, individual judgments, prompts, human worksheets, and `.env` remain strictly outside Git. Every public JSON in `results/03-judging/` is verified by `assert_no_private_leak`.
- **Reproduce offline verification (Python 3.12+ stdlib only):**
  ```sh
  python -m unittest discover -s tests/judging -p 'test_*.py' -v
  python -m unittest discover -s tests -p 'test_*.py'
  python scripts/verify_submission.py
  git diff --check
  ```
