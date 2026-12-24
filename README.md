# Semantic Drift

**When AI edits the text through which people meet a word, does the word come to feel different, and does that last?**

A word can keep its meaning and still feel different to two people, because they met it in different circumstances. "I feel fantastic" is reassuring to most people and unsettling to someone who knows *Tara the Android*. This is cultural valence reversal. The wider idea, observer-conditioned semantics, is that meaning depends on the reader's history as well as the text. If AI now shapes what people read, it may be shaping that history too.

That is a motivation and not a finding. **No human data have been collected in this repository.**

## Where the work stands

| Part | Question | Status |
| --- | --- | --- |
| **[Reader study](protocols/reader-study.md)** | Does AI editing mute the feeling a word picks up from what people read? | **Main study.** Draft with [materials](docs/reader-study-materials.md) and a power simulation. Needs ethics review |
| [Transmission study](docs/study_protocol.md) | Does an AI-made change in feeling pass from person to person after the AI is gone? | Draft. Waits for the reader study |
| [Judge validation](protocols/judge-target-study.md) | Can language models score the feeling towards one thing without absorbing the mood around it? | Registered and ready to [run](docs/judge-target-study.md). A study of tools: it does not hold up the reader study |
| [Connotation Contagion](protocols/connotation-contagion.md) | Does a feeling survive a chain of AI rewrites? | [Pilot](docs/connotation-results.md) finished, paused. Its measures failed their checks, and it has no human observer |
| [Historical English](historical/REPORT.md) | Can past changes in feeling be told apart from changes in meaning? | Audit finished |

## What has been learned so far

- **Change is much harder to measure than level.** Historical methods ranked how words felt in the 1830s moderately well (correlations of 0.39 to 0.44) but tracked change only weakly (0.07 to 0.20, with intervals that include zero). Claims that AI is *speeding up* drift cannot be tested with them.
- **Small language models confuse a word with its surroundings.** When the emotion in a passage concerned something else, the two pilot judges recognised a neutral target in 2 of 4 and 0 of 4 cases. People will therefore rate the outcome in the reader study.
- **The AI-only pilot could not answer its main question.** It ended with no complete comparisons on the transfer measure.

## Reader study in brief

People learn made-up names for household objects. Human writers put each word in warm or cold passages, and each passage is then edited once by a person and once by AI, with the same instruction. Readers see one version, chosen at random, and rate the word itself in a neutral sentence straight away and a week later. If AI editing mutes feeling, the gap between warm and cold words will be smaller after AI editing than after human editing.

A cheap first stage checks whether AI editing changes the passages at all. The larger second stage goes ahead only if it does.

```bash
python -m semantic_drift.reader_study readers --out data/private/reader-allocation.csv
```

```bash
python -m semantic_drift.reader_study precision --out results/reader-study/precision.json
```

The first command needs only Python. The second, a simulation, also needs `numpy` and `scipy`.

## Limits on what can be claimed

1. A result would describe the effect of one AI editing step under the tested conditions. It would not show that AI has changed English.
2. AI output is never a substitute for a human rating.
3. Model versions, prompts and settings are fixed and recorded, and failed calls are kept.
4. Ethics review, consent, data protection and preregistration come before any recruitment. See the [ethics route](docs/ethics_route.md).
5. Results are published whichever way they fall.

## Tests

```bash
python -m unittest discover -s tests -v
```

Requires Python 3.11 or later. No API key, model or participant is needed. Tests of the reader-study analysis are skipped if `numpy` and `scipy` are missing.

## Other documents

- [Literature and novelty audit](docs/connotation-literature.md) and [decision log](docs/connotation-decisions.md)
- Transmission study: [data dictionary](docs/data_dictionary.md), [chain code](semantic_drift/protocol.py), [allocation](semantic_drift/randomization.py), [synthetic dry run](examples/dry_run.py)
- [Norming survey](docs/norming_survey.md) for the transmission study's 20 candidate words, not launched
- [Reproducing the pilot](docs/connotation-reproduction.md), [reproducing the historical audit](historical/README.md) and the [v0.2 archive](protocols/computational-archive.md)

MIT licence. Contributions must not fabricate observations or exaggerate empirical conclusions.
