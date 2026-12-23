# Running the judge target-attribution study

The design is in the [protocol](../protocols/judge-target-study.md). Every step here is free and runs on an ordinary computer. There is no API key to set. All commands are single lines, so they work the same in a Windows, macOS or Linux terminal. Run them from the repository root with Python 3.11 or 3.12.

## Set up

```bash
python -m pip install -r configs/judge-target-requirements.txt
```

```bash
python -m semantic_drift.target_data fetch --data data/computational/judge-target --models
```

This downloads the benchmark and about 2.2 GB of model weights, and checks each file against its pinned SHA-256. `llama-cpp-python` is compiled during installation, so it needs a C++ compiler (on Windows, the "Desktop development with C++" workload of the Visual Studio Build Tools).

```bash
python -m semantic_drift.target_data check
```

If this fails on a fresh Windows checkout, line endings were converted. The repository's `.gitattributes` prevents that for new clones.

## Rehearse on validation data

```bash
python -m semantic_drift.target_judges --source mams-val --limit 10 --data data/computational/judge-target --out data/computational/judge-target/trial
```

Ten sentences per judge show whether the setup works and how long the full run will take. Validation data can be used freely.

## Run the judges and baselines

```bash
python -m semantic_drift.target_judges --source mams-test --data data/computational/judge-target --out data/computational/judge-target/runs
```

```bash
python -m semantic_drift.target_judges --source unseen --data data/computational/judge-target --out data/computational/judge-target/runs
```

```bash
python -m semantic_drift.target_judges --source authored --data data/computational/judge-target --out data/computational/judge-target/runs
```

```bash
python -m semantic_drift.target_baselines predict --source mams-test --data data/computational/judge-target --out data/computational/judge-target/runs
```

```bash
python -m semantic_drift.target_baselines predict --source unseen --data data/computational/judge-target --out data/computational/judge-target/runs
```

Stop and restart at any time: finished calls are kept and not repeated. The test split needs 16,032 short calls. In a 10-sentence validation trial on 4 CPU threads, the speed implied about 3 hours 15 minutes in total. Add `--prompt original` to run only the primary prompt first, about 1 hour 25 minutes at that speed.

## Rate the passages

```bash
python -m semantic_drift.target_ratings build --raters 2 --data data/computational/judge-target --out data/private/judge-target
```

This writes one spreadsheet per rater with 318 rows: the unseen passages mixed with 48 MAMS sentences. Give each person their own file and the [rater guide](judge-target-rater-guide.md). **Rate before looking at any judge's output.** Two raters are much better than one, and ideally the second did not design the study. The `data/private` folder is ignored by git.

```bash
python -m semantic_drift.target_ratings summarise --sheets data/private/judge-target/rater-1.csv data/private/judge-target/rater-2.csv --data data/computational/judge-target --out data/private/judge-target/labels.json
```

## Analyse

```bash
python -m semantic_drift.target_analysis --source mams-test --data data/computational/judge-target --runs data/computational/judge-target/runs --out results/judge-target/mams-test.json
```

```bash
python -m semantic_drift.target_analysis --source unseen --ratings data/private/judge-target/labels.json --data data/computational/judge-target --runs data/computational/judge-target/runs --out results/judge-target/unseen.json
```

```bash
python -m semantic_drift.target_analysis --source authored --data data/computational/judge-target --runs data/computational/judge-target/runs --out results/judge-target/authored.json
```

The reports contain totals only, so they can be committed.

## Check the planning numbers

The baseline choices and the precision table can be reproduced without any model:

```bash
python -m semantic_drift.target_baselines tune --data data/computational/judge-target --out data/computational/judge-target/validation-baselines.json
```

```bash
python -m semantic_drift.target_precision --data data/computational/judge-target --out data/computational/judge-target/precision.json
```

## Sources and licences

| Item | Licence | How it was checked |
| --- | --- | --- |
| MAMS, revision `cddcdb0` | Apache 2.0 | `LICENSE` read at the pinned revision, and all three XML checksums matched, 22 December 2026 |
| SmolLM2 1.7B Instruct GGUF, revision `2d4a76a` | Apache 2.0 | Licence tag and file SHA-256 read from the publisher's repository at the pinned revision, 23 December 2026 |
| Qwen2.5 1.5B Instruct GGUF, revision `91cad51` | Apache 2.0 | Licence tag and file SHA-256 read from the publisher's repository at the pinned revision, 23 December 2026 |
| Unseen passages | MIT, with this repository | Written for the study |

## Optional: Claude judges (paid)

Leave this out unless you decide to spend money. No other command calls it. [Estimated costs](../results/judge-target/claude-cost.json) for the 4,008 questions of the primary prompt, at the half-price batch rates on [Anthropic's pricing page](https://platform.claude.com/docs/en/about-claude/pricing), checked on 22 December 2026:

| Model | 300 output tokens per answer | 800 output tokens | Most the limit allows |
| --- | --- | --- | --- |
| Haiku 5.5 | $0.34 | $0.84 | $1.07 |
| Sonnet 5.6 | $6.84 | $16.86 | $21.34 |
| Opus 5.6 | $13.67 | $33.71 | $42.69 |

The number of output tokens is an assumption until a small trial measures it. The estimate itself is free:

```bash
python -m semantic_drift.target_claude estimate --data data/computational/judge-target
```

`submit` refuses to send anything unless `--max-usd` covers the most the run could cost, and it will not send the same batch twice. It has been tested against a stand-in for the API, never against the real one. Claude Opus 5.6 also requires an account with 30-day data retention.
