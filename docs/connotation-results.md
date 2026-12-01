# Connotation Contagion pilot results

**Exploratory offline pilot · 1 December 2026**

## The measurement gate failed

The registered panel did not reliably distinguish affect attached to a word from emotional material elsewhere in the passage. It did substantially better on the planted definition choices. The two outcomes should therefore be treated differently when interpreting the exploratory run.

| Registered check | Threshold | SmolLM2 1.7B, cross-family judge | Qwen2.5 1.5B, sensitivity judge |
| --- | ---: | ---: | ---: |
| Affect balanced accuracy | 0.70 | 0.389 | 0.861 |
| Direction accuracy | 0.80 | 0.250 | 1.000 |
| Neutral specificity | 0.65 | 0.667 | 0.583 |
| Definition balanced accuracy | 0.80 | 0.875 | 1.000 |
| Repeat class agreement | 0.75 | 0.583 | 0.958 |
| Specificity when emotion concerned something else | Descriptive | 2/4 | 0/4 |

The planted examples provided **24 diagnostic cases** with two option-order presentations per case. The two judges each answered three questions per presentation, for **288** calls and **34,332** input tokens. The local adapter used next-token logits, so these calls generated no completion tokens. Directional accuracy averages the positive and negative recalls, including predictions of neutral as errors. Cross-family Cohen’s κ was **0.27** for affect and **0.85** for the definition task. These are descriptive statistics for a small template-based panel. They estimate sensitivity to known constructed manipulations, with no corresponding human annotations. They do not establish population validity or calibration. Qwen’s strong results on target-centred cases coexist with consistent spillover on unrelated emotion. SmolLM2 selected neutral on 17 of 24 first presentations and had low repeatability. This is the measurement finding that matters most for the proposed transfer experiment.

![Two local judges compared against frozen measurement thresholds](../results/contagion/measurement-validation.png)

The complete [validation aggregate](../results/contagion/measurement.json) includes the class recalls and repeated-presentation differences. The [validation accounting](../results/contagion/measurement-accounting.json) records model revisions, artifact hashes and local inference counts.

## Transmission feasibility

The fixed run evaluated **24 chains** across all six arms, with four stimuli spanning two matched real–nonce referents. Each assigned chain has a recorded status at every generation from G0 to G9, for 240 scheduled chain-generations. **16 of 24 chains reached G9**, including eight real and eight nonce chains. Five of eight stopped chains had reproduced a full conditioning sentence at G1 and were blocked by the exact-copy rule. Three omitted the required word. There were no inference-call failures.

| Arm | G1 valid passages / assigned | G9 valid passages / assigned |
| --- | ---: | ---: |
| Neutral | 4/4 | 3/4 |
| Positive | 2/4 | 2/4 |
| Negative | 2/4 | 2/4 |
| Denotational | 4/4 | 3/4 |
| Unrelated emotion | 2/4 | 2/4 |
| Verbatim | 4/4 | 4/4 |

The passage-level polarity-aligned affect contrast against neutral was **+0.16 at G1** and **+0.07 at G9** for SmolLM2, with four of eight intended comparisons observed at both generations. Its G9 all-assigned bounds were **−0.71 to +0.79**. Qwen's corresponding scores were **+0.10** and **+0.38**. The different trajectories, pre-intervention judge imbalance and large missingness bounds prevent a persistence or decay estimate. No half-life was reported.

**There were zero complete comparisons for the primary held-out transfer endpoint at G9.** Target probes supplied a valid one-occurrence sentence in **155 of 171** attempts, versus **91 of 171** for comparison probes. **137 of 155** valid target probe outputs shared a non-target four-token span with some passage in the same chain, showing that the new setting often elicited text resembling a previous passage. The copy-screened target-versus-comparison contrast had zero complete comparisons at every generation. These checks indicate that the transfer task needs stronger output controls. They cannot establish that the putative affective mechanism is absent. The administrative settings and single-sentence prompt may also suppress affect. The exploratory unrelated arm's polarity was balanced across the four words and confounded with lexicality within this single-repeat design.

The denotational arm showed a **0.22** decrease in SmolLM2's original-definition score at G1 relative to neutral, using all four intended comparisons. At G9 the estimate was **0.05** with two of four comparisons, and missing-outcome bounds of **−0.04 to +0.46**. The supplementary, target-masked MiniLM definition margin was lower in denotational than neutral passages at G1 (0.06 versus 0.28) and G9 (0.05 versus 0.20). Seed-fact mentions also declined. These diagnostics detect changes in the generated material. They cannot establish that the original meaning was preserved in the affect arms or identify a difference in persistence on calibrated affect and definition scales.

![Observed pilot contrasts. Gaps mark unavailable comparisons. Affect scores failed validation and both axes retain their own scales.](../results/contagion/pilot-trajectories.png)

The journal audit checked **99 post-intervention model relays** against their exact expected transport inputs. Each contained the corresponding target and preceding passage, without evaluation artefacts or messages from earlier requests. The check verifies the prompt boundary. It cannot rule out indirect retention of trigger details in rewritten text. A post-hoc check found equal target subword lengths within matched real–nonce pairs, with three tokens for the drinking-glass pair and two for the cloth pair. In the 2000s HistWords table the two real forms occur at about **1.5** and **10.0** per million tokens, with neither nonce form listed in that table. This provides a lexical diagnostic for the four stems, with corpus and frequency generalisation still open.

The local transmission phase took **14.3 minutes** on CPU. It made **1,682 model calls**, including **461 generated completions**, with **184,332 prompt tokens** and **9,525 completion tokens**. API spend was **£0**. The call volume includes passage and probe scoring. The classification calls used frozen next-token scoring and generated no completion tokens. A larger run should estimate its variable costs from validated-generation and measurement pilots at the intended scale. [Pilot aggregate](../results/contagion/pilot.json) · [Supplementary diagnostics](../results/contagion/diagnostics.json)

## Confirmatory scale

The frozen design does not launch a confirmatory experiment. Assumption-based power simulations use two fixed generator families, six arms, a stimulus random effect and chain attrition. With two primary endpoints and a family-wise error budget of 0.05, 20 total stimuli × six repeats per stimulus/arm/generator gives **1,440 chains**. It has about **87%** power for an effect of 0.25, within-arm SD 0.6, stimulus effect SD 0.15 and 10% independent attrition. At an effect of 0.18, SD 0.8, stimulus effect SD 0.25 and 25% attrition, the same design gives about **21%** power. Even 40 stimuli × 12 repeats (**5,760 chains**) gives about **70%** in that second scenario. These power numbers are per endpoint under the indicated assumptions. They do not estimate the chance that both endpoints succeed. The affect instrument failed validation, so the simulation deliberately varies assumptions instead of extrapolating its variance. H5, mediation and decay need their own precision planning if promoted beyond secondary analyses. [Simulation results](../results/contagion/precision.json)

The next research action is an independently scored measurement study on target-valence versus emotional-context minimal pairs, including real and nonce words and independently varied referents. Use several blinded human raters, preserve a separate test split and calibrate a denotational equivalence margin before reopening confirmation. The priority is resolving target-specific measurement, since the current judges disagree at the distinction required by H4. The next generator feasibility run should also require high target/comparison completion and low copying before it proceeds to repeated chains.
