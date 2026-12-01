# Protocol decision log

| Decision | Timing | Outcome exposure |
| --- | --- | --- |
| Replace the tone-prompt contrast with the pulse, eight independent relays and isolated neutral-setting probes. Preserve both editing prompts and use ordinary rewriting for the pilot. | Before pilot freeze, 1 December 2026 | No model pilot outcomes observed. |
| Use two paired real–nonce referents and six conditions. Run a small exploratory CPU pilot on quantised local checkpoints without paid inference. Use SmolLM2 as cross-family primary judge and Qwen as a sensitivity judge. | Before pilot freeze | No model pilot outcomes observed. |
| Use sealed planted manipulations, randomly ordered answer options, an independent affect probe and explicit definition choice. Require the registered gate for confirmatory inference. | Before pilot freeze | No model pilot outcomes observed. The earlier historical audit was available. |
| An adapter API inspection after tool launch showed the installed llama-cpp-python version does not populate the Python scores buffer when all-token logits are disabled. The preflight was stopped before the first score. Use latest-token logits read from the pinned runtime and regenerate the freeze hash. | Before actual validation inference | No validation or transmission scores observed. |
| Allow a small, already frozen exploratory execution pilot after a failed validation gate to quantify generation, leakage and attrition. No confirmatory run follows failure. | Specified at freeze | No model pilot outcomes observed when rule set. |
| Add corpus frequency coverage, generator tokenisation, literal seed-fact mentions, MiniLM definition margin and a post-relay prompt boundary audit. | During execution after validation | Validation results available. The additions are post-hoc diagnostics, separate from the frozen estimands. |
