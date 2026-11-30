# Computational pilot v0.2 — draft, not frozen
Separate from the human study; no human data or empirical results. Research question: does adding an explicit tone-preservation instruction to otherwise identical iterative rewriting change model-inferred nonce-word valence while preserving referents?

## Design
G0–G4 only. No computational washout: copying cannot test persistence. Two active arms share the same base prompt; tone preservation is the sole added instruction. Verbatim is deterministic copying, not a causal comparator. Each generation receives only the previous passage and target word. Five independently screened stimuli, two pinned rewriters, ten independent chains per stimulus/model/active arm (200 chains, 800 rewrite calls). Select stimuli and counterbalance forms before generation; record exclusions and fresh baseline ratings separately from screening. Pilot is exploratory, not powered confirmation.

## Measurement
Common two-model held-out judge panel, neither family used for rewriting. Blind judges to arm, generation and rewriter; randomize presentation. Fixed 0–100 nonce-word probe, 50 neutral. Report judge-specific scores, mean, absolute-agreement ICC and repeated identical-text ratings. Agreement is not human validity. Independent screening band 40–60 (provisional). NRC VAD context score over ±10 word tokens, report coverage and missing when no match; pin lexicon/version and tokenizer. Human scale mapping (x+3)/6*100 is unvalidated.
Fidelity: blinded referent-preservation rubric comparing current passage to both previous and original; binary decision plus reason. Freeze rubric and adjudication before run. Keep failures in primary observed-chain analysis; passing-only sensitivity is post-treatment selected. Report missing/failed chains by arm, no silent retries or substitutions. Edit distance and embedding similarity are diagnostics, not proof of fidelity.

## Analysis
Primary signed contrast: mean(G4−G0) in rewrite minus tone-preserving arm, balanced over stimulus and rewriter. Secondary absolute drift contrast; report each model and stimulus, categorical generation trajectories, judge sensitivity and fidelity failure rates. Rewriter fixed effects; bootstrap chains within design cells, conditional on sampled stimuli/models. Shared baseline uncertainty must be propagated where relevant; no population-wide generalization. Report nulls. Verbatim repeated ratings estimate measurement variability. Stop if material copy-score drift or ICC below 0.5; define material threshold before run.

## Freeze gates
Pin exact provider snapshots, common held-out judge families, decoding settings, stimulus manifest, screening procedure, fidelity rubric, copy-score tolerance, missingness policy, lexicon license/version and total API budget including fidelity/retries. Run synthetic tests and one-stimulus one-model smoke test before scaling. Freeze before empirical pilot; changes logged in v2.md. No human recruitment, dashboard or new hypotheses.
