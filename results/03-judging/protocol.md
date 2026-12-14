# M3 Evaluation Protocol — Three-Round Blind AI Judging & Bilingual Calibration

- **Protocol Version:** `m3-three-round-isolated-v1`
- **Course / Team / Role:** COE025 Project 4 · Team Wolves · M3 (AI Judging & Human Evaluation)
- **Frozen Benchmark Manifest:** [`results/02-data/frozen-devtest.json`](../02-data/frozen-devtest.json)
  - Dataset: `openlanguagedata/flores_plus` (`devtest`), revision `286d1e920e5ad8cf3a5bbbb5baac111d13d082de`
  - LF-normalized SHA-256: `f47b560a8ecc550a0b9f96cb29a5b25431511eb2e245988eaca5054913299d91`
  - Translation model evaluated: `facebook/nllb-200-distilled-600M` (revision `f8d333a098d19b4fd9a8b18f94170487ad3f821d`)
- **Validated Input Provenance (Stored Strictly Outside Git):**
  - Forward (`uzn_Latn → kaz_Cyrl`, M1): `devtest-1012.jsonl` (SHA-256 `c74bd4239ba08462ce9e56a5b14278b6f29ee35ed8019f08a9601a3f7a775e48`, 1,012 items)
  - Reverse (`kaz_Cyrl → uzn_Latn`, M2): `nllb-devtest-1012.jsonl` (SHA-256 `af20a898848dcf6e2295bce646482627ef6a9a18efa46e2ce4e08b4dc428d72a`, 1,012 items)
  - Paired verification: exact `source` ↔ `reference` swap across all 1,012 IDs (`"0"`–`"1011"`), zero empty translations, zero missing records.

---

## 1. Evaluation Scope & Sampling Policy

- **Primary Held-Out Scope:** Full coverage of all **1,012 Forward pairs** and **1,012 Reverse pairs** (**2,024 pairs total**, **6,072 individual round judgments** across Rounds 1, 2, and 3).
- **Direction Isolation:** Forward (`uzn_Latn → kaz_Cyrl`) and Reverse (`kaz_Cyrl → uzn_Latn`) are evaluated, decoded, calibrated, and reported completely separately. Neither direction's results are pooled.
- **No Metric Substitution:** Every AI judgment is produced by genuine language-model linguistic reasoning over the blinded source sentence and candidate pair. BLEU, chrF, string overlap, length ratios, and heuristics are never used to assign judgment labels.

---

## 2. Blind Randomization & Session Isolation

- **Deterministic Seed:** `42`.
- **Per-Item A/B Assignment:** `build_blind_assignments(direction, frozen_ids, seed=42)` deterministically maps each `(direction, id)` independently to `{"A": "direct", "B": "pivot"}` or `{"A": "pivot", "B": "direct"}` via SHA-256-seeded PRNG.
- **Opaque Evaluation IDs:** Each item receives an opaque identifier (`fwd_eval_XXXX` / `rev_eval_XXXX`) mapped in a private key file strictly outside Git. Packets are shuffled deterministically so sequential ID order reveals nothing.
- **Strict Blinding:** Every judging prompt hides route names (`direct`, `pivot`, `NLLB`), English pivot intermediates (`pivot_en`), automatic metric scores, prior round decisions, and system summaries.
- **Genuine Fresh-Session Isolation:** Each batch in Round 1, Round 2, and Round 3 is evaluated by a brand-new, single-use isolated LLM workflow agent that sees **only** its blinded inline batch packet and cannot access prior rounds, blind keys, or other agents.

---

## 3. Three-Round Judging Procedure

- **Allowed Labels:** `A`, `B`, `TIE`, `REVIEW`
  - `TIE` is a valid substantive decision (both translations comparably good or comparably flawed).
  - `REVIEW` is an abstention (linguistic uncertainty, ambiguity, or insufficient evidence requiring human review).
- **Round 1 (Blind Linguistic Judgment):** Presents `{evaluation_id, source_lang, target_lang, source, candidate_A, candidate_B}` without reference.
- **Round 2 (Position-Bias Control):** Fresh isolated session with **Candidate A and Candidate B swapped** for every record, without exposing Round 1 votes, explanations, or reference.
- **Round 3 (Reference-Aware Judgment):** Fresh isolated session presenting `{evaluation_id, source_lang, target_lang, source, reference, candidate_A, candidate_B}` (reference as supporting evidence; valid paraphrases accepted), keeping route identities and Round 1/2 votes hidden.
- **Structured Output Schema:** Each record stores `evaluation_id`, `direction`, `round`, `label`, `confidence` (`high|medium|low`), concise evidence-based `reason`, `error_categories`, `requires_review`, `prompt_version`, `judge`, and UTC `timestamp`.

---

## 4. Decoding & Final-Label Conflict Resolution Policy

All raw votes (`A`, `B`, `TIE`, `REVIEW`) are decoded privately into canonical labels (`direct`, `pivot`, `TIE`, `REVIEW`) before comparing across rounds. Original votes for all three rounds are always preserved privately.

Two explicit, transparent aggregation policies are reported side-by-side:

1. **Primary Conservative Policy (`conservative_default`, Section 12):**
   - **Three identical decoded decisions:** accept the unanimous decision (`direct`, `pivot`, or `TIE`).
   - **Two matching substantive decisions (`direct`, `pivot`, or `TIE`) + one `REVIEW`:** retain the majority substantive decision and explicitly flag the abstention (`has_review_vote = true`, `flagged_for_human_review = true`).
   - **Conflicting `direct` vs. `pivot` preferences** (in R1 vs. R2 or R3): assign `REVIEW` and flag for independent bilingual human review.
   - **Reference-round preference changes** (e.g., unanimous blind decision overridden in R3): explicitly flag (`r3_changed_from_blind_consensus = true`) and assign `REVIEW`.
   - **Unresolved ambiguity / low-confidence escalation / `>= 2` `REVIEW` votes:** assign `REVIEW`.
2. **Strict Consensus Sensitivity Check (`strict_consensus`, repo baseline):**
   - Accepts a non-`REVIEW` final label **only** when all three rounds agree identically with zero `REVIEW` votes and zero conflicts; any disagreement or `REVIEW` yields `REVIEW`.

---

## 5. Statistical Methodology & Explicit Denominators

Computed separately for `uzn_Latn → kaz_Cyrl` and `kaz_Cyrl → uzn_Latn`:
- **Coverage** = `decided_count / total_eligible_records`, where `decided_count = direct + pivot + TIE` (`TIE` counts as a decision; `REVIEW` is an abstention).
- **Abstention rate** = `REVIEW / total_eligible_records`.
- **Win / Tie rates** reported both over `total_eligible_records` and over `decided_count` (explicitly labeled), with exact two-sided binomial / McNemar-style sign test (`direct` vs. `pivot` on decisive items) and Wilson 95% confidence intervals.
- **Position bias metrics:** R1 vs. R2 decoded agreement rate, position-swap conflict rate, A-slot preference rate, B-slot preference rate, and same-slot bias (`raw_r1 == raw_r2 == "A"` or `"B"`).
- **Reference influence:** R3 change rate relative to blind R1/R2 consensus, R3 conflict count, and human-review queue size.

---

## 6. Independent Human Evaluation & Calibration

- **Validated Real Human Sample:** 50 deterministically sampled frozen IDs per direction (`seed=42`) annotated completely blind by independent bilingual reviewer `reviewer_1` (no AI labels, no Direct/Pivot identities, no automatic metrics exposed).
- **Single-Reviewer Design:** One independent human reviewer per direction (`reviewer_1`); inter-reviewer Cohen's Kappa is explicitly marked not applicable / not calculated (never fabricated).
- **AI–Human Cohen's Kappa ($\kappa$):** Computed separately per direction over matched non-`REVIEW` substantive decisions (`direct`, `pivot`, `TIE`), reporting $N_{\text{overlap}}$, $N_{\text{matched}}$, excluded `REVIEW` counts, 3×3 confusion matrix, $p_o$, $p_e$, $\kappa$, and safe ID-only disagreement logs. Undefined $\kappa$ ($N_{\text{matched}} = 0$ or $p_e = 1.0$) is reported explicitly as `null` with explanation.

---

## 7. Bonuses & Limitations

- **Council of Judges & Jev (TypeSafe AI):** Implemented and offline-verified (`tests/judging/`). Live execution requires external provider credentials (`OPENAI_API_KEY` / `ANTHROPIC_API_KEY` / `TYPESAFE_API_KEY`). No provider or Jev output is ever simulated.
- **Supplementary API Cross-Check:** Prior Gemini 3.5 Flash-Lite API pilot (10/10 Forward + 10/10 Reverse) and partial 251/1,012 Forward API checkpoint are preserved separately as cross-judge diagnostic evidence without being mixed into the primary 1,012-item isolated judging ledger.
