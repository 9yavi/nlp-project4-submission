# Questions after the talk

[Slides](Wolves.pdf) · [Speaker script](SPEAKER_SCRIPT.md) · [Exact scores and sample sizes](REVIEW_SHEET.md)

## Translation choices

**Why Northern Uzbek and Kazakh?**

Someone reading a travel notice needs the correct place and time. We wanted to see if an extra language step would keep those details. Our [benchmark](../results/02-data/README.md) covers general text, so travel motivates the question and does not define the test domain.

**What exactly is an English pivot?**

The model first translates the source into English and then translates that English output into the target language. We saved the English text so we could tell which step lost a detail.

**How did you make the comparison fair?**

We froze 1,012 aligned IDs and used the same reference for both routes. For the reverse run we swapped the source and reference. Each NLLB step used the same 600M checkpoint and four beams. We compare routes within a model because decoding settings vary across model families.

**What do the tags and four beams mean?**

`uzn_Latn` selects Northern Uzbek in Latin script, `kaz_Cyrl` selects Kazakh in Cyrillic and `eng_Latn` selects English. Beam search keeps several promising partial translations at each step. We used a beam width of four for NLLB.

**Why report both BLEU and chrF₂?**

BLEU rewards matching sequences of words. chrF₂ compares character sequences, so a word with a different ending can still receive partial credit. Both compare against a reference and can miss a serious factual error. Neither score is a percentage of correct sentences.

**Does English always hurt?**

No. Hy-MT3 improved into Uzbek through English, and M2M100 also benefited in that direction. Direct NLLB still had the highest baseline scores into Uzbek. The experiment shows which route worked here. It does not establish why the models differ. [Model comparison](../results/02-reverse/full-matrix.md)

## Training and evaluation

**What is LoRA?**

Low-rank adaptation trains a small set of additional weights while keeping the base weights fixed. We tested one adapter per direction and one shared adapter. Updating the last two decoder blocks was a separate comparison.

**Did you train on the test data?**

We used OPUS Wikimedia for training, reserved 250 pairs for validation and screened for overlap with FLORES+. We kept 13,485 training pairs. We reused the test set in follow-up experiments, so the number fix needs confirmation on fresh examples. [Data preparation](../data/README.md)

**Did using more training data cause the improvement?**

We cannot isolate that effect. The 5,000-pair and 13,485-pair runs also differed in training settings. The clearest comparison is separate LoRA against the original NLLB model on the same test IDs. Its forward BLEU gain was 1.15 points. [Paired intervals](../results/02-reverse/adaptation-comparison.md)

**How did you avoid judging bias?**

We hid the route names, repeated the comparison with the candidates swapped in a fresh session and then showed the reference. We decoded all votes back to their routes and flagged conflicts. These controls help detect order effects. Some disagreements remain. [Protocol](../results/03-judging/protocol.md)

**Was the entire run a Gemini API evaluation?**

The full three-round evaluation used the isolated workflow judge recorded as `isolated-workflow-agent (flash)`. We kept the smaller Gemini API run separate. Council and Jev had offline tests only. [Judge provenance](../results/03-judging/README.md)

**Why are the win rates different from 86%?**

The win rate asks how often Direct won when the AI chose a route. Human agreement asks how often one reviewer and the AI picked the same label on a smaller sample. Agreement includes ties and excludes REVIEW. It measures consistency, not translation accuracy.

**Why only 37 and 42 items? What does kappa mean?**

The reviewer labeled 50 items per direction. REVIEW excluded 13 into Kazakh and 8 into Uzbek. Cohen’s kappa adjusts agreement for chance. It was 0.7752 and 0.7255 respectively. We had one human reviewer, so we cannot measure agreement between two people. [Calibration](../results/03-judging/calibration.json)

## Error analysis

**Was the missing time in a real travel notice?**

The opening is hypothetical. The [actual example](../results/04-errors/cases.jsonl), ID 230, describes a program start. Both outputs kept 8:30 local time and dropped 15:00 UTC. English kept both, which locates the pivot error in the second step.

**How did you fix 1015?**

The tokenizer treated the original dash as unknown. We replaced it with an ordinary hyphen before translation. That restored 10-15. Normalization alone reduced mismatches from 19 to 12. The wider rule, which also checks units and clocks and can fall back to the pivot, brought the count to 11. [Number experiment](../results/01-forward/number-preservation.md)

**What did a fact graph add?**

We wrote down who carried what, how many and where before translating two original examples. A pronoun replaced Ali in one direct output. Different spellings of another name made the score sensitive to the matching rule. The [graph scores](../results/04-errors/prospective/README.md) are provisional AI annotations. A bilingual reviewer still needs to verify them.

**What would you test next?**

We would evaluate on unseen travel notices, add a second bilingual reviewer and independently check how well names, dates and quantities survive. The team prepared an exchange test, but no other group returned results.
