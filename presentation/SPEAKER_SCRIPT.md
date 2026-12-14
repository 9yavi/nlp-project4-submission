# Team Wolves speaking script

[Slides](Wolves.pdf) · [Printable script](SPEAKER_SCRIPT.pdf) · [Questions and answers](QUESTIONS.md)

**180 words, about 1 minute 53 seconds.** The times allow for slide changes. The headings are cues. Speak only the paragraphs.

## 1. Does English help Uzbek–Kazakh translation? (0:00–0:14)

Imagine a travel notice with a missing time. Would translating through English help? We tested this between Northern Uzbek and Kazakh.

## 2. Direct NLLB scored higher in both directions (0:14–0:35)

We used just over a thousand sentence pairs from FLORES. We ran NLLB directly and through English in both directions. Direct translation scored higher on BLEU for word sequences and chrF for characters.

## 3. English helped Hy-MT3 translate into Uzbek (0:35–0:52)

We tried three more models. When Hy-MT3 translated into Uzbek, English raised its character score from thirty-four to forty-seven. Direct NLLB still scored higher.

## 4. LoRA improved direct translation (0:52–1:10)

We trained small adapters on Wikimedia translations. Into Kazakh, LoRA raised BLEU from about fourteen to fifteen. Into Uzbek, the shared and separate adapters scored almost the same.

## 5. The AI judge chose direct NLLB more often (1:10–1:31)

We hid the route names, swapped their positions, then showed the reference. When the AI chose a winner, it favored direct translation. One bilingual reviewer agreed with the AI in about eighty-six percent of comparable cases.

## 6. What gets lost in translation? (1:31–1:53)

In one example, English kept the time but both Kazakh outputs lost it. In another, ten to fifteen became a single number. A simple hyphen restored the range. We’d start with direct NLLB and check critical details separately.
