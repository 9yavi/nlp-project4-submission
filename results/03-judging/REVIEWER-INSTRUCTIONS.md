# Bilingual Translation Evaluation — Reviewer Instructions

Thank you for participating in this independent bilingual translation evaluation for **Northern Uzbek** and **Kazakh**.

You will compare two anonymous translations (**Translation A** and **Translation B**) of the same source sentence and decide which translation is better overall.

> **Independence & Blinding Rules**
> - Complete your ratings **independently**. Do not discuss individual sentences or compare labels with any other reviewer before submitting your file.
> - Do not use automated translation tools or AI assistants to choose labels.
> - Both translations are anonymous; judge each row strictly on the text shown in `source`, `candidate_A`, and `candidate_B`.

---

## 1. Your Worksheet Format

You will receive a UTF-8 CSV file (for example, `forward-human-worksheet.csv` or `reverse-human-worksheet.csv`) with these seven columns:

| Column | Editable? | Description |
| --- | :---: | --- |
| `direction` | **Do not edit** | Translation direction for the row |
| `id` | **Do not edit** | Stable sentence identifier |
| `source` | **Do not edit** | Original source sentence |
| `candidate_A` | **Do not edit** | First anonymous candidate translation |
| `candidate_B` | **Do not edit** | Second anonymous candidate translation |
| `human_label` | **Fill every row** | Your judgment: `A`, `B`, `TIE`, or `REVIEW` |
| `notes` | Optional (recommended for `REVIEW`) | Short reason for your decision or flag |

**Important file-handling rules:**
- Save the completed file as **UTF-8 CSV** (in Excel: *Save As → CSV UTF-8 (Comma delimited) (.csv)* so Cyrillic and Uzbek Latin characters are never corrupted).
- Do **not** add, delete, reorder, or duplicate rows.
- Do **not** edit `direction`, `id`, `source`, `candidate_A`, or `candidate_B`.

---

## 2. Accepted `human_label` Values

Every row must have **exactly one** of the following four values in `human_label` (uppercase recommended; leading/trailing spaces are ignored):

| Value | Meaning | When to Use |
| :---: | --- | --- |
| `A` | **Translation A is better** | Candidate A conveys the source meaning more accurately and/or naturally than Candidate B. |
| `B` | **Translation B is better** | Candidate B conveys the source meaning more accurately and/or naturally than Candidate A. |
| `TIE` | **Equivalent overall quality** | Both candidates are equally good (including identical translations) **or** equally flawed with no clear winner. `TIE` is a valid decision. |
| `REVIEW` | **Low confidence / needs inspection** | You cannot reliably judge the pair because the source sentence is unclear, specialized terminology is ambiguous, or a critical difference requires secondary review. Add a brief explanation in `notes`. |

Never leave `human_label` blank and never enter any other text (such as `Yes`, `1`, `Equal`, or `Both`) in the `human_label` column.

---

## 3. Separate Direction Instructions

### A. Forward Evaluation: Northern Uzbek → Kazakh (`uzn_Latn → kaz_Cyrl`)
- **Source (`source`):** Northern Uzbek in **Latin script**.
- **Candidates (`candidate_A`, `candidate_B`):** Kazakh in **Cyrillic script**.
- **What to watch closely:**
  1. **Uzbek apostrophe & lexical distinctions:** Check whether Uzbek words with apostrophes (such as `o'`, `g'`, `to'qqiz`, `o'n`) and closely related Turkic false friends are translated with the right Kazakh meaning rather than shifted to a wrong category or literal stem.
  2. **Kazakh Cyrillic script integrity:** Prefer proper Kazakh Cyrillic orthography (`ә, ғ, қ, ң, ө, ұ, ү, һ, і`). Penalize untranslated Uzbek Latin words, Russian calques where natural Kazakh is expected, or mixed-script corruption (except proper nouns/acronyms where Latin is normal in Kazakh).
  3. **Kazakh morphology & agreement:** Check case endings, possessive suffixes, verb tense/voice, and negation.

### B. Reverse Evaluation: Kazakh → Northern Uzbek (`kaz_Cyrl → uzn_Latn`)
- **Source (`source`):** Kazakh in **Cyrillic script**.
- **Candidates (`candidate_A`, `candidate_B`):** Northern Uzbek in **Latin script**.
- **What to watch closely:**
  1. **Kazakh-specific letters & lexical meaning:** Verify that Kazakh words containing `ә, ғ, қ, ң, ө, ұ, ү, һ, і` and Kazakh idioms are accurately rendered in Northern Uzbek rather than misread or omitted.
  2. **Northern Uzbek Latin script integrity:** Prefer standard Northern Uzbek Latin orthography (`o'`, `g'`, `sh`, `ch`, `ng`). Penalize leftover Kazakh Cyrillic characters, untranslated Kazakh words, or mixed-script text.
  3. **Uzbek grammar & naturalness:** Check case suffixes, verb tense/aspect, negation, and natural word order.

---

## 4. Quality Assessment Guide (Priority Order)

When comparing `candidate_A` and `candidate_B`, weigh criteria in the following priority order:

1. **Meaning & Factual Accuracy (Highest Priority)**
   - **Core meaning:** Does the translation preserve who did what to whom, cause/effect, conditions, and negation?
   - **Critical facts:** Check **person names, place names, organizations, numbers, numeric ranges, dates, clock times, units, and quantities**. Dropping a date/time, altering a number, or substituting an entity (e.g., wrong animal, person, or location) is a **major error**.
   - **Hallucinations / omissions:** Penalize added information not in the source or missing clauses/events.
2. **Target-Script & Language Correctness**
   - The output should be in the target language and expected script (Kazakh Cyrillic for Forward; Northern Uzbek Latin for Reverse).
   - Untranslated source fragments, wrong-language words, or garbled tokens are serious errors.
3. **Grammar, Morphology & Fluency**
   - If both candidates preserve the same meaning and facts, prefer the one with better grammar, correct inflection/case endings, and more natural phrasing in the target language.
4. **How to Break Close Ties**
   - **One factual error vs. minor stylistic awkwardness:** Choose the factually accurate translation.
   - **Both completely accurate with only trivial wording differences:** Choose `TIE`.
   - **Both contain equally severe meaning/factual errors:** Choose `TIE` (and optionally note why in `notes`).
   - **Genuine uncertainty:** Choose `REVIEW` and write a short note in `notes` (do not guess randomly).

---

## 5. Pre-Submission Checklist for Reviewers

Before returning your completed CSV file, please check:
- [ ] File is saved as **UTF-8 CSV** (open in a plain text editor to confirm Cyrillic/Uzbek characters are readable, not `???`).
- [ ] All rows are still present in the original order (50 rows for the calibration sample, or 1,012 rows for the full set).
- [ ] No edits were made to `direction`, `id`, `source`, `candidate_A`, or `candidate_B`.
- [ ] Every row has a `human_label` of `A`, `B`, `TIE`, or `REVIEW` (zero blank cells).
- [ ] Every `REVIEW` row includes a brief explanation in `notes`.
- [ ] Rename your file with your reviewer ID before sending it back privately (e.g., `forward-completed-reviewer1.csv` or `reverse-completed-reviewer1.csv`).
