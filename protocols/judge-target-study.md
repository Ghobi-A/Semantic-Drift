# Do language-model judges score the right target?

**Study `judge-target-study-1`. The design is frozen when the pull request that adds this file is merged.** The merge commit is the timestamp. [`configs/judge-target-freeze.json`](../configs/judge-target-freeze.json) holds the SHA-256 of every file that can change a result, and the code refuses to touch outcome data if one of them differs.

## Question

A passage can praise one thing and only mention another. When a judge is asked about the second, does it answer about the second, or does the praise spill over? The pilot suggested a problem: on passages where the emotion concerned something else, the two judges recognised a neutral target in 2 of 4 and 0 of 4 cases ([pilot results](../docs/connotation-results.md)). Four cases cannot settle it. This study asks the same question of 500 sentences labelled by people.

## What was already known

- The pilot's results for both judges, including the failed measurement gate.
- The MAMS test sentences, labels and class counts. They were used to plan the sample size.
- Every baseline's results on the MAMS **validation** split ([results](../results/judge-target/validation-baselines.json)).

No judge has been run on any MAMS sentence, and no baseline has been scored on the MAMS test split. The unseen passages have no labels yet.

## Hypotheses

Each is tested once per local judge, which makes four tests.

- **H1, spillover.** Net spillover on neutral targets differs from zero. A positive value means the neighbour's sentiment leaks onto the target.
- **H2, added value.** The judge's within-sentence concordance differs from that of the supervised baseline.

A clear "no" is as informative as a "yes". If the judges fail H2, a small classifier fitted on public data measures target sentiment as well as they do, and the judges should not be used as instruments here.

## Materials

| Set | Passages | Labels | Role |
| --- | --- | --- | --- |
| MAMS test ([paper](https://aclanthology.org/D19-1654/), [data](https://github.com/siat-nlp/MAMS-for-ABSA)) | 500 sentences, 1,336 targets | Published human labels | The only set used for the four tests |
| Unseen passages ([file](../configs/judge-target-unseen.json)) | 96 passages, 192 targets, 12 everyday domains, no restaurants | Two blind human raters | Checks whether the MAMS result is an artefact of memorised data |
| Authored development cards | 144 cards, 4 concept families | Author's intention | Crosses target and neighbour sentiment exactly |

MAMS has been public since 2019, so any judge may have seen it. The unseen passages were written on 22 December 2026, after both local judges were released, so those judges cannot have seen them. A language model (Claude) wrote them. They are therefore independent of the local judges but not of the optional Claude judges, and their labels come only from people. The authored holdout families from the [earlier protocol](target-calibration.md) stay sealed.

## Judges

SmolLM2 1.7B Instruct (Hugging Face) and Qwen2.5 1.5B Instruct (Alibaba Cloud): the two pilot judges, from two providers, with the same pinned weights, runtime and next-token scoring. The primary prompt is the pilot question word for word. A second prompt, `defined`, adds one sentence giving the rater guide's meaning of "neutral". It separates real spillover from a different idea of what neutral means, and it is secondary.

Claude Haiku 5.5, Sonnet 5.6 and Opus 5.6 are an **optional paid extension**. The study is complete without them. If they are run, they form their own family of tests and cannot change the result for the local judges. Any further judge needs a dated amendment before it is run.

## Baselines

All are fitted on the MAMS training split only.

| Baseline | Sees | Validation concordance |
| --- | --- | --- |
| Majority class | nothing | 0.500 |
| Sentence only | the sentence, not which target is asked about | 0.501 |
| Target only | the target's words | 0.674 |
| Lexical window | the target and five words either side | 0.795 |
| Supervised classifier | window, nearest words, clause, wider context and target | **0.819** |

The supervised classifier is logistic regression. Its settings, and its role as the comparison for H2, were chosen on the validation split.

## Measures

**Primary**

- *Within-sentence concordance.* Take every pair of targets in a sentence with different human labels. A pair scores 1 if the judge orders it as people did, 0.5 for a tie and 0 otherwise. Average within each sentence, then across sentences.
- *Net spillover.* Take neutral targets whose sentence contains exactly one polarity. Compute how often the judge gives the target that polarity, minus how often it gives the opposite one. Do this separately beside positive and beside negative neighbours, then average the two. A judge that always says "positive" scores zero.

**Secondary:** balanced accuracy, direction accuracy (mean recall of positive and negative targets), neutral recall, joint pair accuracy, agreement between judges, and the `defined` prompt.

A local judge's class probabilities are averaged over the three option orders. Its label is the most probable class and its score is P(positive) − P(negative). Claude returns only a letter, so its label is the majority over the three orders, its score is their mean, and it is compared with the baseline's labels read the same way.

## Error types

Every wrong answer gets exactly one name.

| Name | Human label | Judge says | Another target in the sentence has the judge's label |
| --- | --- | --- | --- |
| Sentiment spillover | neutral | positive or negative | yes |
| Incorrect target attribution | positive or negative | the opposite polarity | yes |
| Polarity inversion | positive or negative | the opposite polarity | no |
| Neutral-class ambiguity, over-read | neutral | positive or negative | no |
| Neutral-class ambiguity, missed | positive or negative | neutral | not considered |
| Unresolved | any | no usable label | not considered |

A matching neighbour is consistent with a cause and does not prove one, because random errors also match sometimes. The net measures correct for this. Net spillover does so for neutral targets. *Net misattribution* does so for the rest: the rate of opposite-polarity answers when a neighbour has that polarity, minus the rate when none does.

## Answer order

Each question is asked three times, so that every option appears once in each position. Order effects are reported apart from accuracy: how often all three orders agree, how far the use of A, B and C departs from equal shares, and accuracy when the correct option sits at A, B or C.

## Statistics

- Targets in one sentence are not independent, so **whole sentences** are resampled: 5,000 draws, percentile 95% intervals. All methods share the same draws, which keeps comparisons paired.
- Two-sided bootstrap p-values, Holm-adjusted across the four primary tests at 0.05. Claude judges, if run, are adjusted within their own family.
- Everything else is descriptive and has intervals but no claims of significance. The authored cards have four concept families, too few for intervals.

## Exclusions and missing answers

No MAMS sentence is excluded. A target with any missing option order is "unresolved", and counts as wrong. If more than 1% of a local judge's answers are missing, the analysis stops until the judge is rerun. Claude refusals and unreadable replies also count as unresolved, and their number is reported.

Unseen passages are analysed only when both raters gave the same class to both targets. "Mixed", "unclear" and blank ratings do not count as a class. The number set aside and the agreement between raters are always reported. With a single rater, that person's labels are used and described as such.

## When a judge counts as usable

All six conditions must hold on the MAMS test split. The first four thresholds are the pilot's.

1. Balanced accuracy of at least 0.70.
2. Direction accuracy of at least 0.80.
3. Neutral recall of at least 0.65.
4. The same answer in all three orders for at least 75% of targets. (The pilot used two.)
5. The upper end of the 95% interval for net spillover is below 0.10.
6. The lower end of the 95% interval for concordance minus the supervised baseline is above zero.

## Precision

From [simulated judges on the real sentence structure](../results/judge-target/precision.json), 1,000 studies per setting, using the strictest step of the Holm procedure:

| True value | Chance of detecting it, 500 sentences | 128 sentences |
| --- | --- | --- |
| Net spillover 0.05 | 49% | 12% |
| Net spillover 0.08 | 91% | 29% |
| Net spillover 0.10 | 98% | 44% |
| Concordance 0.04 above the baseline | 26% | 6% |
| Concordance 0.08 above the baseline | 92% | 31% |

The study can find moderate spillover. It will often miss a difference in concordance of 0.04. The simulation assumes a within-sentence correlation of 0.2 and independent errors between judge and baseline. Shared errors would narrow the paired comparison.

## Changes to the earlier protocol

[`target-calibration.md`](target-calibration.md) planned the MAMS comparison and is left as written. This study replaces its MAMS section, before any judge was scored on MAMS:

| Earlier plan | Now | Reason |
| --- | --- | --- |
| 128 test sentences | All 500 | 128 is too few to find moderate spillover (table above) |
| Descriptive only | Two primary measures and four adjusted tests | Commits to an answer in advance |
| Untuned baselines, no majority class | Adds majority class and a tuned supervised classifier | A fairer bar |
| Warriner valence average | Dropped | It only ranks targets, and the supervised baseline is stronger |
| No error types | Four types, defined above | Shows how judges fail, not only how often |

Its human-rating plan for the main experiment, and the sealed holdout, are unchanged.

## Deviations

After the merge, any change to a frozen file needs a dated row in the [decision log](../docs/connotation-decisions.md) saying what changed, why, and whether any test results had been seen, together with a new freeze file. Results are published whichever way they fall.

## Limits

- Restaurant reviews show whether a judge can follow a target. They say nothing about learned associations with new words, so passing **does not reopen** the main experiment's confirmation gate.
- MAMS publishes one label per target and no individual ratings. Raters also relabel 48 MAMS sentences, to show how closely people reproduce those labels.
- A neutral target beside praise may be faintly positive to a reader. Some apparent spillover may be label noise. The authored cards, where wording is held fixed, are the check on this.
- Both free judges are small. The result does not generalise to larger models.
