# M3 Human Evaluation Coordinator Guide & Kappa Reporting Template

This document covers coordinator-side validation, independent two-reviewer import, and Cohen's Kappa reporting for M3.

> **Blinding & Privacy Rules (Coordinator Only)**
> - **Never** share this document, `*-blind-key.json`, AI judgment journals, or route names (`direct` / `pivot`) with human reviewers.
> - Share **only** [`REVIEWER-INSTRUCTIONS.md`](REVIEWER-INSTRUCTIONS.md) and the corresponding blind worksheet CSV from `C:\Users\cumal\Desktop\m3-private\`.
> - Keep all completed human CSVs, decoded human JSONs, blind keys, and AI journals strictly **outside Git** in `C:\Users\cumal\Desktop\m3-private\`.
> - **Never fabricate human labels or compute reported Kappa from synthetic data.**

---

## 1. Private Worksheet Locations (Outside Git)

| Direction | Sample Size | Blind Worksheet (Share with Reviewers) | Private Blind Key (Never Share) |
| --- | ---: | --- | --- |
| **Forward** (`uzn_Latn → kaz_Cyrl`) | 50 | `C:\Users\cumal\Desktop\m3-private\human-forward-sample50\forward-human-worksheet.csv` | `C:\Users\cumal\Desktop\m3-private\forward\forward-blind-key.json` |
| **Forward** (`uzn_Latn → kaz_Cyrl`) | 1,012 | `C:\Users\cumal\Desktop\m3-private\human-forward-full\forward-human-worksheet.csv` | `C:\Users\cumal\Desktop\m3-private\forward\forward-blind-key.json` |
| **Reverse** (`kaz_Cyrl → uzn_Latn`) | 50 | `C:\Users\cumal\Desktop\m3-private\human-reverse-sample50\reverse-human-worksheet.csv` | `C:\Users\cumal\Desktop\m3-private\reverse\reverse-blind-key.json` |
| **Reverse** (`kaz_Cyrl → uzn_Latn`) | 1,012 | `C:\Users\cumal\Desktop\m3-private\human-reverse-full\reverse-human-worksheet.csv` | `C:\Users\cumal\Desktop\m3-private\reverse\reverse-blind-key.json` |

---

## 2. Coordinator Validation Checklist for Returned CSV Files

Before importing any returned CSV from a reviewer, verify all items below (our importer `src.judging.human_eval import` also enforces these programmatically and rejects invalid files):

1. **Encoding:** Valid UTF-8 (with or without BOM); Kazakh Cyrillic and Uzbek Latin characters are intact.
2. **Exact header:** `direction,id,source,candidate_A,candidate_B,human_label,notes`.
3. **Unmodified content:** `direction`, `id`, `source`, `candidate_A`, and `candidate_B` match the original exported worksheet byte-for-byte.
4. **Expected row count:** Exactly `50` rows for the 50-item calibration sample (or `1,012` for full).
5. **ID integrity:** Zero duplicate IDs, zero missing IDs, and every ID exists in the matching blind key.
6. **Valid labels:** Zero blank `human_label` cells; every value is strictly in `{A, B, TIE, REVIEW}` (case-insensitive, normalized to uppercase on import).
7. **Independence check:** Confirm both reviewers completed their files before seeing each other's labels, AI judgments, or Direct/Pivot identities.

Quick read-only pre-check command (validates one returned CSV against the exported original without modifying either file):

```powershell
python -c "import csv; from pathlib import Path
orig = list(csv.DictReader(open(r'$ORIG_CSV', encoding='utf-8-sig', newline='')))
ret  = list(csv.DictReader(open(r'$RETURNED_CSV', encoding='utf-8-sig', newline='')))
assert len(orig) == len(ret), f'row count mismatch: {len(orig)} vs {len(ret)}'
for i, (a, b) in enumerate(zip(orig, ret), 1):
    for col in ('direction', 'id', 'source', 'candidate_A', 'candidate_B'):
        assert a[col] == b[col], f'row {i} modified column {col}'
    lbl = (b.get('human_label') or '').strip().upper()
    assert lbl in {'A', 'B', 'TIE', 'REVIEW'}, f'row {i} invalid label: {lbl!r}'
print('CSV VALIDATION PASSED:', len(ret), 'rows')"
```

---

## 3. Procedure for Importing Two Independent Reviewers' Answers

Save the returned files outside Git (for example in `C:\Users\cumal\Desktop\m3-private\human-forward-sample50\` and `human-reverse-sample50\`) without overwriting the original blank worksheets.

### Consensus Policy for Two Independent Reviewers
- Both reviewers' individual decoded decisions are preserved privately in `per_reviewer_decisions` and `per_reviewer_records`.
- When Reviewer 1 and Reviewer 2 **agree** on an item (`direct`, `pivot`, `TIE`, or `REVIEW`), that label becomes the human consensus decision.
- When Reviewer 1 and Reviewer 2 **disagree** (or either selects `REVIEW`), the item is flagged in `reviewer_conflict_ids` and its consensus decision becomes `REVIEW` (abstention) under both `strict_or_majority` and `strict_unanimous` — never silently guessed or overridden.

### Forward (`uzn_Latn → kaz_Cyrl`) Two-Reviewer Import

```powershell
$PRIV = "$HOME\Desktop\m3-private"

python -m src.judging.human_eval import `
  "$PRIV\human-forward-sample50\forward-completed-reviewer1.csv" `
  "$PRIV\human-forward-sample50\forward-completed-reviewer2.csv" `
  --reviewer-id bilingual_1 `
  --reviewer-id bilingual_2 `
  --direction "uzn_Latn → kaz_Cyrl" `
  --blind-key "$PRIV\forward\forward-blind-key.json" `
  --private-output-dir "$PRIV\human-forward-sample50" `
  --allow-partial
```

*(Omit `--allow-partial` if importing all 1,012 rows matching the full blind key. Output is written privately to `forward-human-decoded.json`.)*

### Reverse (`kaz_Cyrl → uzn_Latn`) Two-Reviewer Import

```powershell
python -m src.judging.human_eval import `
  "$PRIV\human-reverse-sample50\reverse-completed-reviewer1.csv" `
  "$PRIV\human-reverse-sample50\reverse-completed-reviewer2.csv" `
  --reviewer-id bilingual_1 `
  --reviewer-id bilingual_2 `
  --direction "kaz_Cyrl → uzn_Latn" `
  --blind-key "$PRIV\reverse\reverse-blind-key.json" `
  --private-output-dir "$PRIV\human-reverse-sample50" `
  --allow-partial
```

---

## 4. Computing Inter-Reviewer & AI–Human Cohen's Kappa

Once both real AI judgments (`forward-judgments.jsonl` / `reverse-judgments.jsonl`) and real imported human evaluations (`forward-human-decoded.json` / `reverse-human-decoded.json`) exist, run `src.judging.kappa` separately for each direction:

```powershell
$PRIV = "$HOME\Desktop\m3-private"

# Forward calibration -> updates results/03-judging/calibration.json["directions"]["uzn_Latn → kaz_Cyrl"]
python -m src.judging.kappa `
  --direction "uzn_Latn → kaz_Cyrl" `
  --ai-journal "$PRIV\forward\forward-judgments.jsonl" `
  --human-decoded "$PRIV\human-forward-sample50\forward-human-decoded.json" `
  --evidence-status held_out

# Reverse calibration -> updates results/03-judging/calibration.json["directions"]["kaz_Cyrl → uzn_Latn"]
python -m src.judging.kappa `
  --direction "kaz_Cyrl → uzn_Latn" `
  --ai-journal "$PRIV\reverse\reverse-judgments.jsonl" `
  --human-decoded "$PRIV\human-reverse-sample50\reverse-human-decoded.json" `
  --evidence-status held_out
```

`src.judging.kappa` automatically computes and stores in `results/03-judging/calibration.json` (with zero private text leakage):
- **`ai_vs_human`:** Human consensus vs. AI final label — 3×3 confusion matrix (`direct`, `pivot`, `TIE`), observed agreement ($p_o$), expected agreement ($p_e$), Cohen's Kappa ($\kappa$), matched count, decided fraction, excluded `REVIEW` breakdown, safe disagreement IDs, and undefined-$\kappa$ explanations.
- **`per_reviewer_vs_ai`:** Individual AI vs. `bilingual_1` and AI vs. `bilingual_2` Cohen's Kappa.
- **`inter_reviewer_agreement`:** Pairwise `bilingual_1__vs__bilingual_2` Cohen's Kappa, observed/expected agreement, confusion matrix, and disagreement IDs.

---

## 5. Verified AI–Human Agreement Report (Populated From Real Data)

> **Current Status:**
> - **Offline verification passed** (`tests/judging/`).
> - **Real human assessments validated (single reviewer per direction):** Anonymized bilingual reviewer `reviewer_1` completed both the 50-item Forward (`uzn_Latn → kaz_Cyrl`) and 50-item Reverse (`kaz_Cyrl → uzn_Latn`) blind worksheets (`0` validation errors; original submissions preserved unchanged outside Git).
> - **Inter-reviewer Cohen's Kappa:** Not applicable / not calculated (1 human reviewer per direction: `reviewer_1`).
> - **Final held-out AI–Human Cohen's Kappa completed:** Computed per direction in [`calibration.json`](calibration.json) against the full 1,012-item bidirectional `isolated-workflow-agent (flash)` judgments.

### A. Human Assessment Summary (`reviewer_1`, 1 Reviewer Per Direction)

| Direction | Reviewer ID | Sample Size | Validated | Blind `A` | Blind `B` | Blind `TIE` | Blind `REVIEW` | Inter-Reviewer $\kappa$ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `uzn_Latn → kaz_Cyrl` (Forward) | `reviewer_1` | 50 | 50 / 50 | 17 | 22 | 9 | 2 | Not applicable (single reviewer) |
| `kaz_Cyrl → uzn_Latn` (Reverse) | `reviewer_1` | 50 | 50 / 50 | 26 | 20 | 3 | 1 | Not applicable (single reviewer) |

### B. AI–Human Agreement (AI Final Label vs. `reviewer_1`, 50 Items Per Direction)

| Direction | Comparison | Total Overlapping | Matched Decisions | Excluded `REVIEW` | $p_o$ | $p_e$ | Cohen's Kappa ($\kappa$) | Disagreements |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `uzn_Latn → kaz_Cyrl` (Forward) | AI vs. `reviewer_1` | 50 | **37** | 13 | **0.8649** | 0.3988 | **`0.7752`** | 5 |
| `kaz_Cyrl → uzn_Latn` (Reverse) | AI vs. `reviewer_1` | 50 | **42** | 8 | **0.8571** | 0.4796 | **`0.7255`** | 6 |

### C. Confusion Matrices (Over Decided Labels `direct`, `pivot`, `TIE`)

**Forward (`uzn_Latn → kaz_Cyrl`, $N_{\text{matched}} = 37$):**

| AI \ Human (`reviewer_1`) | `direct` | `pivot` | `TIE` |
| --- | ---: | ---: | ---: |
| **`direct`** | 17 | 1 | 2 |
| **`pivot`** | 0 | 12 | 1 |
| **`TIE`** | 0 | 1 | 3 |

**Reverse (`kaz_Cyrl → uzn_Latn`, $N_{\text{matched}} = 42$):**

| AI \ Human (`reviewer_1`) | `direct` | `pivot` | `TIE` |
| --- | ---: | ---: | ---: |
| **`direct`** | 24 | 2 | 2 |
| **`pivot`** | 0 | 11 | 0 |
| **`TIE`** | 0 | 2 | 1 |

### D. Disagreement Investigation Log (Safe ID-Only Public Summary)
- Populate from `results/03-judging/calibration.json` → `directions[<dir>].ai_vs_human.disagreements` (each entry contains `id`, `ai_label`, `human_label`, and `disagreement_type` with no private benchmark text), and coordinate with M4 by direction and stable ID without exposing hidden A/B mappings.
