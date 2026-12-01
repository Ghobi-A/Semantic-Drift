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

The planted examples provided **24 diagnostic cases** with two option-order presentations per case. Directional accuracy averages the positive and negative recalls, including predictions of neutral as errors. Cross-family Cohen’s κ was **0.27** for affect and **0.85** for the definition task. These are descriptive statistics for a small template-based panel. They estimate sensitivity to known constructed manipulations, with no corresponding human annotations. They do not establish population validity or calibration. Qwen’s strong results on target-centred cases coexist with consistent spillover on unrelated emotion. SmolLM2 selected neutral on 17 of 24 first presentations and had low repeatability. This is the measurement finding that matters most for the proposed transfer experiment.

![Two local judges compared against frozen measurement thresholds](../results/contagion/measurement-validation.png)

The complete [validation aggregate](../results/contagion/measurement.json) includes the class recalls and repeated-presentation differences. The [validation accounting](../results/contagion/measurement-accounting.json) records model revisions, artifact hashes and local inference counts.

## Confirmatory scale

The frozen design does not launch a confirmatory experiment. Assumption-based power simulations use two fixed generator families, six arms, a stimulus random effect and chain attrition. With two primary endpoints and a family-wise error budget of 0.05, 20 total stimuli × six repeats per stimulus/arm/generator gives **1,440 chains**. It has about **87%** power for an effect of 0.25, within-arm SD 0.6, stimulus effect SD 0.15 and 10% independent attrition. At an effect of 0.18, SD 0.8, stimulus effect SD 0.25 and 25% attrition, the same design gives about **21%** power. Even 40 stimuli × 12 repeats (**5,760 chains**) gives about **70%** in that second scenario. Those assumptions are deliberately varied and are not estimates from the failed affect instrument. H5, mediation and decay need their own precision planning if promoted beyond secondary analyses. [Simulation results](../results/contagion/precision.json)

The next research action is an independently scored measurement study on target-valence versus emotional-context minimal pairs, including real and nonce words and independently varied referents. Use several blinded human raters, preserve a separate test split and calibrate a denotational equivalence margin before reopening confirmation. The priority is resolving target-specific measurement, since the current judges disagree at the distinction required by H4.
