# Semantic Drift

**Immediate experimental priority: Connotation Contagion.** Can a one-time affective association attached to a word survive successive independent LLM rewrites, influence the word’s use in a fresh context and leave its original referent intact?

| Research component | Role |
| --- | --- |
| Connotation Contagion | Primary computational experiment with pulse, post-treatment relays and held-out context probes. Start with the [protocol](protocols/connotation-contagion.md), [prior-work audit](docs/connotation-literature.md), [pilot results](docs/connotation-results.md) and [reproduction guide](docs/connotation-reproduction.md). The [v0.2 archive](protocols/computational-archive.md) records the pivot. |
| Judge validation | Registered study of whether language-model judges score the target they are asked about or absorb nearby sentiment, checked against human labels. Design and code are ready, results are pending. Start with the [protocol](protocols/judge-target-study.md) and the [run guide](docs/judge-target-study.md). |
| Historical English | Completed measurement audit using published corpora and annotated benchmarks. See the [historical report](historical/REPORT.md) and [reproduction guide](historical/README.md). |
| Human transmission | Future controlled study of human participants and model-mediated rewriting. The original implementation, norming and ethics materials are below. No human transmission outcomes have been collected. |

## What the pilot established

**The main hypothesis remains open.** The [pilot](docs/connotation-results.md) found two separate problems. Improving the judge alone would leave the second one unresolved.

| Question | Observation | What to check next |
| --- | --- | --- |
| Did the score track the target word? | SmolLM2 scored 38.9% balanced accuracy on affect and 87.5% on definition. Qwen scored 86.1% on affect but classified zero of four neutral targets correctly when the emotion concerned something else. | On matched passages, vary the target’s tone while holding the surrounding tone fixed, then reverse those roles. Compare each contrast to blinded human ratings. Four distractor cases flag a risk but cannot estimate its frequency reliably. |
| Could the transfer test measure a change? | Only 91 of 171 comparison probes and 155 of 171 target probes met the one-occurrence rule. Of those 155, 137 shared a non-target four-token span with an earlier passage. No complete primary comparison survived at generation nine. | Pilot the prompts on development words. Track paired completion and copying by arm and generation. A missing pair supplies no estimate of transfer. |

### Before a new confirmation run

1. Keep the [frozen judge study](protocols/judge-target-study.md) intact. Restaurant reviews test target selection. A pass there cannot validate associations learned for novel words.
2. Use the [calibration design](protocols/target-calibration.md) to compare target sensitivity and context spillover separately on real and invented words. Account for repeated raters and concept families. Check preservation of meaning against a human-calibrated equivalence margin.
3. Before opening the authored holdout, record the minimum acceptable target response, maximum context effect, precision requirements and paired completion and copying limits. Choose them from development data and the smallest meaningful effect. Keep the holdout sealed during prompt revision.
4. If either measurement or completion fails, report that failure. Treat the main effect as unresolved even if a subset of successful chains looks promising.

These are review recommendations. They leave the registered analyses and thresholds unchanged.

## Research motivation

Cultural Valence Reversal describes the possibility that the same words evoke different feelings after different cultural or personal experiences. As a conceptual example, “I feel fantastic” can sound reassuring in an ordinary conversation and unsettling to someone who associates it with *Tara the Android*. The expression can retain its literal meaning as its emotional associations change. This illustration motivates the research and supplies no study observations.

The broader question is whether generative models participate in the formation and transmission of linguistic meaning. Each observer interprets language through an interaction of stimulus, prior associations and immediate context. Repeated transmission may therefore produce trajectories that decay, amplify or converge toward model-dependent attractors. This computational study manipulates prompt exposure and measures the resulting text behaviours. Human cultural and epistemic implications remain questions for separate studies.

## Human transmission protocol

Can LLM rewriting change how human participants evaluate a novel word, and does that effect persist after the model is removed from a transmission chain?

## Research question

In controlled iterated-learning chains, does adding a fixed LLM rewriting step change the *affective connotation* of a novel lexical item relative to human-only transmission, while its *denotation* is approximately preserved? Does any difference persist through two subsequent human-only generations?

The original observer-conditioned semantics proposal is the theoretical motivation, not an already validated causal explanation of historical language change. The principal empirical target is much narrower.

## Conditions and generation convention

Both arms start from identical generation-zero (`g0`) vignette seeds. One human participant supplies a valence rating, a denotation paraphrase, a confidence rating and a newly written vignette in each generation `g1`–`g6`.

- **Human-only:** each `g1`–`g6` participant receives the previous text *without* an LLM step.
- **Human editor (active control):** a separately recruited human editor performs the same type of clarity/fluency rewrite on incoming edges to g1–g4; no editor on g5–g6.
- **LLM-mediated:** exactly four edges are mediated: `g0→g1`, `g1→g2`, `g2→g3`, and `g3→g4`.
- **Washout:** `g4→g5` and `g5→g6` transmit human text *without* an LLM step in both arms.

Both editor arms use the **same pinned instruction** (SHA-256-verified in the core protocol). Token-normalised Levenshtein edit magnitude is recorded for each incoming edge and evaluated descriptively, not included automatically as a post-treatment primary covariate. Human editors should be drawn from the same eligible participant pool with separate roles and no same-chain collisions.

The model's operation is a fixed, versioned rewriting instruction intended to improve clarity while preserving intended meaning and the exact target word. Sentiment preservation must **not** be explicitly requested. An LLM rewrite is **not** a substitute for a human observation.

## Start here

- [Protocol draft](docs/study_protocol.md) — hypotheses, estimands, controls and open decisions
- [Data dictionary](docs/data_dictionary.md) — auditable records and data governance
- [Implementation](semantic_drift/protocol.py) — strict, immutable six-generation chain transition
- [Balanced randomisation](semantic_drift/randomization.py) — deterministic chain assignments and counterbalanced nonce forms
- [Example dry run](examples/dry_run.py) — *synthetic only*, never research evidence

Run the dependency-free tests:

```bash
python -m unittest discover -s tests -v
python -m examples.dry_run
```

Requires Python 3.11+. No provider API keys or recruited participants are needed for the core tests. The dry run uses identity rewrites to exercise provenance and washout boundaries; it cannot estimate semantic or connotational drift.

## Scientific boundaries

1. **Unit of independent replication:** transmission chain. The proposed three-arm design includes a human-editor active control to isolate differences between editing protocols. Multiple words judged by one participant are correlated repeated measures.
2. **Main outcomes:** human valence ratings; independent, blinded human ratings of denotational fidelity. Embedding-based scores are supplementary diagnostics.
3. **Primary contrast (draft):** LLM editor minus human editor at generation 4; compare generation 4 and generation 6 contrasts for washout attenuation. The human-only arm is an unedited drift baseline.
4. **Model versioning:** do not silently substitute model versions, prompts, decoding parameters, or failed provider calls.
5. **Causal scope:** a controlled result would establish an effect of the *specified rewriting intervention under the tested conditions*, not that LLMs caused societal semantic change.
6. **Human research:** secure ethics/data-protection review, consent and a registered analysis plan **before** collecting confirmatory participant data.

## Exploratory stimulus norming (not yet launched)

The draft includes **20 candidate concepts** and a **40-slot balanced incomplete-block design** (10 items per participant; 20 observations per concept). These are prospective allocations, **not collected observations**. See [the norming instrument](docs/norming_survey.md) and [candidate inventory](norming/candidates.csv).

```bash
python -m norming.export_assignments --out norming_assignments.csv
python -m norming.preview --slot 1 --out norming-preview.html
# Open norming-preview.html locally; this does not submit to a server.
# After approved human data collection only:
python -m norming.summary path/to/approved_responses.csv
```

Apply the fixed pilot screening rules in [the norming protocol](docs/norming_survey.md): 20 valid ratings, reject if the 95% CI excludes 0 or |mean| > 0.5, plus at least 90% adjudicated denotation agreement and 85% initial two-rater agreement. Passing is **not proof of neutrality**; independent validation remains required.

Do not use the offline preview as a live Prolific questionnaire; it only exports local files. Study launch requires approved consent/privacy materials, persistent capture, stable Prolific session mapping and a completion redirect.

## Roadmap

- [x] Define deterministic three-arm chain/washout invariants, provenance schema and tests
- [x] Document first protocol and candidate analysis plan
- [ ] Screen the 20 candidate concepts using frozen valence / blinded denotation criteria, then independently validate 8–12 retained concepts
- [ ] Implement a privacy-conscious participant interface, backed by durable storage and blinded independent ratings
- [ ] Integrate and pin one LLM rewriting provider with complete request/response logs
- [ ] Pilot measurement reliability and chain-level variance; simulation-based sample-size determination
- [ ] Ethics approval / data protection and preregistration
- [ ] Recruit, run and analyse the confirmatory experiment

MIT licence. Contributions must not fabricate observations or exaggerate empirical conclusions.

## Run the precision simulation from an installed package

Install with `python -m pip install '.[analysis]'`, then run
`semantic-drift-analysis precision --out precision.json` from any directory.
The simulation uses seed 5157 and 4,000 draws per scenario. It uses synthetic
inputs and requires no participant data or model credentials. The results
describe design assumptions. Use `semantic-drift-analysis --help` to see
the analysis stages that require local study files.
