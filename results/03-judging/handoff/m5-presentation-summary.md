# M3 → M5 Presentation Handoff Summary

All numbers below come directly from verified held-out artifacts ([`judgments.json`](../judgments.json) and [`calibration.json`](../calibration.json)) covering **all 1,012 Forward and 1,012 Reverse FLORES+ `devtest` pairs (`6,072` genuine isolated LLM judgments)** plus **50/50 independent blind human evaluations per direction (`reviewer_1`)**.

---

## Key Takeaways for Slides

1. **Direct translation significantly outperforms English-pivot in BOTH directions** on `facebook/nllb-200-distilled-600M`:
   - **Forward (`uzn_Latn → kaz_Cyrl`):** Direct wins **379 vs. 279** (`57.6%` of decisive pairs, 95% CI `[53.8%, 61.3%]`, exact sign-test $p = 0.00011$), with `116` `TIE` and `238` `REVIEW` (`76.5%` coverage).
   - **Reverse (`kaz_Cyrl → uzn_Latn`):** Direct wins **419 vs. 267** (`61.1%` of decisive pairs, 95% CI `[57.4%, 64.7%]`, exact sign-test $p = 1.0 \times 10^{-8}$), with `104` `TIE` and `222` `REVIEW` (`78.1%` coverage).
2. **Three-round blind judging shows high position stability and low slot bias:**
   - R1 vs. R2 consistency: **83.6% (Forward)** and **85.3% (Reverse)**.
   - Same-slot bias (`A→A` or `B→B`): only **2.3% (Forward)** and **1.6% (Reverse)**.
   - Reference-round (`R3`) altered blind R1/R2 consensus on **7.1% (Forward)** and **7.3% (Reverse)** of items — all flagged for human review.
3. **Strong independent bilingual human calibration (`reviewer_1`, 50 blind items/direction):**
   - **Forward:** $p_o = 86.5\%$ (`32/37` matched), **Cohen's $\kappa = 0.775$** (`13` excluded `REVIEW`).
   - **Reverse:** $p_o = 85.7\%$ (`36/42` matched), **Cohen's $\kappa = 0.725$** (`8` excluded `REVIEW`).
4. **High cross-judge consistency against external Gemini 3.5 Flash-Lite REST API (reported separately):**
   - Across `251` overlapping Forward items (`97` matched non-`REVIEW` decisions), $p_o = 95.9\%$, **$\kappa = 0.922$**; across `10` Reverse pilot items (`5` matched), $p_o = 100.0\%$, $\kappa = 1.000$.

---

## Presentation-Ready Figures (`results/03-judging/figures/`)

1. **Direct vs. Pivot vs. TIE vs. REVIEW (Forward & Reverse):**
   `01_final_route_comparison.png` / `01_final_route_comparison.svg`
2. **Three-Round Stability (R1 Blind vs. R2 Swapped vs. R3 Reference-Aware):**
   `02_three_round_breakdown.png` / `02_three_round_breakdown.svg`
3. **Position Consistency, Coverage, Same-Slot Bias & Reference Change Rate:**
   `03_position_bias_and_reference.png` / `03_position_bias_and_reference.svg`
4. **AI vs. Independent Human (`reviewer_1`) 3×3 Confusion Matrices & Cohen's $\kappa$:**
   `04_ai_human_calibration.png` / `04_ai_human_calibration.svg`

---

## Honest Limitations to Include on Slides

- **Single bilingual human reviewer (`reviewer_1`):** 50 blind items per direction provide substantial calibration evidence ($\kappa = 0.775$ / $0.725$), but inter-reviewer human $\kappa$ could not be computed without a second independent bilingual annotator.
- **Conservative abstention (~22–24% `REVIEW`):** Any conflict between rounds is intentionally routed to `REVIEW` rather than forced, prioritizing precision of decided labels over 100% forced coverage.
- **Bonuses (Council & Jev):** Fully implemented and offline-tested in `src/judging/`, with live runs pending external multi-provider and TypeSafe AI credentials.
