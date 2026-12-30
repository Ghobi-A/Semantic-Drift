# Does AI editing change how a word feels to people?

**Reader study, draft 1 · 24 December 2026. Not preregistered, not ethically approved, no data collected.** Settings are in [`configs/reader-study.json`](../configs/reader-study.json). Everything participants would see is in the [materials](../docs/reader-study-materials.md).

## Question

A word can keep its meaning and still feel different to two people, because they met it in different circumstances. "I feel fantastic" is reassuring to most people and unsettling to someone who knows *Tara the Android*.

This study asks what happens when AI edits the text through which people meet a word:

1. Does AI editing mute the feeling that a human writer attached to the word, more than human editing does?
2. If so, is the difference still there a week later, with no further AI text?

## How this tests the original idea

The founding claim was that P(Y | X, O, C) differs from P(Y | X): the feeling Y depends on the observer O, and not only on the text X and context C. Here the test sentence, the definition and the setting are the same for everybody. The only thing that differs is what each reader read beforehand, and that is assigned at random. The observer's history becomes the experimental treatment.

- **Cultural valence reversal** is the difference between readers who met a word in warm passages and readers who met it in cold ones.
- **AI as a participant in meaning** is how much of that difference survives AI editing, compared with human editing.

## Why flattening, and not just "more positive"

- When ChatGPT-era models rephrased tweets, positive scores fell from 0.126 to 0.095 and negative scores from 0.123 to 0.083. For Amazon reviews the falls were only 2% and 5% ([Wang et al., 2025](https://doi.org/10.1093/pnasnexus/pgaf034)). A study of argument rewriting also found movement towards neutral and no general positive bias ([CLEAR, 2025](https://arxiv.org/abs/2509.15027)).
- If warm text cools and cold text warms, an average over all words shows nothing. The study therefore measures the **gap** between warm and cold.

New words do pick up feeling from passages, with a limit that decides the materials: this was found for words naming **concrete** things and not for abstract ones ([Lana and Kuperman, 2024](https://doi.org/10.1080/15475441.2023.2246438)). The 20 candidate concepts in [`norming/candidates.csv`](../norming/candidates.csv) are abstract practices, so this study uses 16 new words for household objects.

People also adopt words from chatbots ([Yakura et al., 2026 version](https://arxiv.org/abs/2409.01754), a preprint). A search on 24 December 2026 found no study of whether AI-edited text changes how a word *feels* to people. The search was not exhaustive.

## Design

**Materials.** For each word, two writers each write a warm packet and two each write a cold one. A packet is three passages of 25 to 40 words. That gives 64 packets. Each is then edited twice, separately: once by a person and once by one pinned AI model. Both get the same instruction, `SHARED_EDITOR_INSTRUCTION` in [`protocol.py`](../semantic_drift/protocol.py), and one passage at a time. The instruction does not mention feeling.

### Stage 1: did the editing change the passages?

48 raters each judge 32 packets for tone, from 0 (very negative) to 100 (very positive). They see the original, human-edited and AI-edited versions, never two versions of one packet, and are not told which is which.

**Continue to stage 2 only if all three hold:**

1. After human editing, warm packets score at least 30 points above cold ones.
2. AI editing removes at least a third of that gap.
3. The difference between AI and human editing is significant at 0.05.

If not, the study stops and stage 1 is published. A smaller change in the passages could not be detected in the words at an affordable size, so stage 2 would waste money and people's time.

### Stage 2: did it change the words?

200 different people read all 16 words, each in one version: four warm and human-edited, four warm and AI-edited, four cold and human-edited, four cold and AI-edited. Allocation is randomised in balanced blocks of eight.

| Step | What happens |
| --- | --- |
| Read | For each word: its definition, then its three passages |
| Pause | One minute of simple sums |
| Meaning | Choose the word's definition from four |
| Feeling | See the definition again and the same neutral sentence, then use three sliders |
| 6 to 9 days later | Meaning and feeling again, with no passages |

The definition is always shown before the sliders, so everybody rates the same meaning. The outcome is the mean of the three sliders, from 0 to 100, with 50 neutral.

## Tests

**Flattening** = (warm − cold after human editing) − (warm − cold after AI editing). A positive value means AI muted the feeling.

1. **Primary:** flattening straight after reading differs from zero.
2. **Primary:** flattening after a week differs from zero. This is tested only if the first test succeeds, so both can use 0.05.

**Check on the method.** If warm words do not feel better than cold ones after *human* editing, the method failed and says nothing about AI.

**Secondary, reported with intervals and no claims of significance:** the overall shift (AI minus human, averaged over warm and cold), the share of the gap removed, meaning accuracy by editor, and the results without readers who guessed that AI was involved.

The model is least squares with an effect for each reader and each packet. Errors are clustered by reader and by word, using the larger of the one-way and two-way errors and a *t* distribution with 15 degrees of freedom. The code was written before any data: `estimate` in [`reader_study.py`](../semantic_drift/reader_study.py).

## What size of effect it can find

These are simulations with assumed spreads, 600 studies per row ([full table](../results/reader-study/precision.json)).

| AI removes this share of the gap | Straight after, 120 readers | Straight after, 200 readers | After a week, 160 return |
| --- | --- | --- | --- |
| None (false alarms) | 3% | 3% | 5% |
| A fifth | 26% | 38% | 19% |
| A third | 59% | **79%** | 48% |
| A half | 90% | **98%** | 78% |

- The starting gap is assumed to be 14 points, and 10 after a week. In [an earlier study](https://doi.org/10.1177/17470218241308221), meanings people gave to words from positive and negative stories differed by 1.09 on a 1–9 scale, which is about 14 points here. That is a different measure, and the one-week figure is a guess.
- The spread between readers comes from [published word ratings](https://doi.org/10.3758/s13428-012-0314-x) on a single scale. Averaging three sliders should do somewhat better.
- If edits vary more than assumed, detecting a third falls from 79% to 61%.
- The one-week column ignores the condition that the first test must succeed, so true chances are slightly lower. **A week later is the weak point.** A null result there would not show that the effect faded.
- In stage 1, a true loss of a third passes the "at least a third" rule only about half the time, and a true loss of a fifth passes about 2% of the time. On the published figures above, stopping after stage 1 is a likely outcome.

## Rules fixed in advance

- **AI editor.** One widely used general-purpose chat model with a dated version, at default settings, with a fresh request per passage. Save every raw output. Use the first valid one.
- **Valid passage.** The word appears exactly once, spelt correctly. An invalid edit is returned once. If it fails again, the packet is replaced in both versions before anyone rates it.
- **Exclusions.** Failing both attention checks, or spending under three seconds on more than half of the passages. Excluded readers are replaced in the same allocation slot. Ratings are never a reason to exclude.
- **Writers and editors must not use AI.** About 30% of crowd workers did so on a summarising task, and asking them not to while disabling paste roughly halved it ([Veselovsky et al., 2023](https://arxiv.org/abs/2310.15683)). Undetected use would make the two versions more alike and hide an effect. Do both, record paste attempts, and ask at the end with no penalty for saying yes.
- **No early looks** at stage 2 ratings, and results are published whichever way they fall.

## What each result would mean

| Result | Reading |
| --- | --- |
| Stage 1 stops | Under these conditions, AI editing did not mute the passages enough to test further |
| Flattening now and after a week | AI editing weakened the feeling a new word acquired, and this lasted without more AI text |
| Flattening now, unclear after a week | An immediate effect. Whether it lasts is unknown |
| No clear flattening | Report which sizes the interval rules out. This is not proof of no effect |
| Reverse flattening | AI editing sharpened the feeling. The idea of AI as a muting force is wrong here |

## What it cannot show

- That AI has changed English, or is speeding up change. That needs a trustworthy measure of change over time, and the [historical audit](../historical/REPORT.md) did not find one.
- That the feeling passes on to other people. The [transmission study](../docs/study_protocol.md) is for that, and should wait for this result.
- Anything about other models, other languages, familiar words or abstract ideas.
- In stage 2, the size of effect in passages that AI changes less. Only materials that pass stage 1 are used.

## Cost and time

At £9 an hour and [Prolific's fees](https://researcher-help.prolific.com/en/articles/445239-what-is-your-pricing), with VAT on the fee. The minutes are estimates until people are timed.

| | People × minutes | Payments | Total, standard fee | Total, academic fee |
| --- | --- | --- | --- | --- |
| Stage 1 | 16 writers × 35, 16 editors × 25, 48 raters × 17 | £266 | **£403** | £373 |
| Stage 2 | 200 readers × 18, then 160 × 7 | £708 | **£1,072** | £991 |

The academic rate needs an institutional email address.

## Before anyone is recruited

1. Get an ethics decision and settle who controls the data ([route](../docs/ethics_route.md), [email draft](../docs/reader-study-materials.md#email-about-ethics-review)). City St George's advises at least four weeks.
2. Choose the AI model and record its version.
3. Have two people check the 16 words and definitions for unwanted associations. So far they have only been compared with a list of common words.
4. Time three consenting people on each task and correct the pay.
5. Freeze this file, the settings and the code, and preregister both stages.

## Left out on purpose

- **An unedited group in stage 2.** It would take a third of each reader's words away from the main comparison. Stage 1 includes the originals and shows which editor moved the tone.
- **A rating before reading.** It would reveal the purpose and invite consistent answers.
- **AI judges.** The outcome is what people feel, so people rate it. This study does not depend on the [judge validation](judge-target-study.md).
