# Connotation Contagion reproduction

The computational pilot uses offline CPU inference. The inputs are original short stimuli, a locally obtained version of the Warriner word norms and publisher-hosted Apache-licensed GGUF weights. Model requests, captured responses, token accounting and audit metadata are logged inside the ignored `data/computational/` tree. Only aggregate outputs are intended for the PR.

## Set up the run

From the repository root with Python 3.11 or 3.12:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r configs/contagion-requirements.txt
python -m unittest discover -s tests -v
```

If your machine lacks a compatible llama-cpp-python wheel, install a C/C++ compiler and set the compiler explicitly. The frozen run used `CC=gcc CXX=g++ CMAKE_BUILD_PARALLEL_LEVEL=6 CMAKE_ARGS='-DGGML_NATIVE=ON -DGGML_OPENMP=ON'` when installing llama-cpp-python 0.3.16. The recorded run used Python 3.12. The adapter environment resolved NumPy 2.5.5, Jinja2 3.1.6 and diskcache 5.6.3. The aggregate analysis used NumPy 2.3.5, SciPy 1.17.0 and Matplotlib 3.10.8. Sampling and forced-choice scores can vary with platform, llama.cpp build, threading and model versions. No provider determinism is assumed.

```bash
contagion_data=data/computational/contagion
contagion_models="$contagion_data/models"
mkdir -p "$contagion_models"
python - "$contagion_models" <<'PY'
import json
from pathlib import Path
import sys
from urllib.request import urlretrieve

cfg = json.loads(Path("configs/contagion-pilot.json").read_text())
for spec in cfg["models"].values():
    url = f'https://huggingface.co/{spec["repository"]}/resolve/{spec["revision"]}/{spec["artifact"]}'
    urlretrieve(url, Path(sys.argv[1]) / spec["file"])
PY
git clone https://github.com/JULIELab/XANEW.git "$contagion_data/XANEW"
git -C "$contagion_data/XANEW" checkout 87a6d970161accd70f8856ae3d8795d54c89938e

python -m semantic_drift.contagion_run validation --models "$contagion_models" \
  --out "$contagion_data/validation"
python -m semantic_drift.contagion_analysis validation \
  --input "$contagion_data/validation/scores.json" --accounting "$contagion_data/validation/accounting.json" \
  --out "$contagion_data/measurement.json"

python -m semantic_drift.contagion_run transmission --models "$contagion_models" \
  --norms "$contagion_data/XANEW/Ratings_Warriner_et_al.csv" \
  --validation-report "$contagion_data/measurement.json" --out "$contagion_data/transmission"
python -m semantic_drift.contagion_analysis transmission \
  --input "$contagion_data/transmission/scores.json" --accounting "$contagion_data/transmission/accounting.json" \
  --out "$contagion_data/pilot.json"

python -m semantic_drift.contagion_analysis precision --out "$contagion_data/precision.json"
python -m semantic_drift.contagion_analysis figures \
  --validation-report "$contagion_data/measurement.json" --input "$contagion_data/pilot.json" \
  --out "$contagion_data/figures"
```

The `contagion-freeze.json` manifest binds source files, exact evaluation prompts, model artifacts and local norm bytes. Use a single writer per output directory. Restart with the same paths and settings to resume without redoing completed calls. Each event stores the prompt, generation seed, model role, sampling parameters or label order, timestamp, response, token counts, finish status and elapsed time. The provenance file maps each role to the artifact revision and CPU runtime. Failed calls are retained as failures and do not silently rerun. Append a decision and use a new directory for changed parameters or new models.

The validation aggregate reports both judge families; the confirmatory-analysis command `python -m semantic_drift.contagion_uncertainty` refuses to estimate intervals if validation failed or if the design lacks the minimum independent clusters and replication. On qualifying data it resamples matched concept clusters and whole replicate bundles, yields 97.5% terminal intervals for the two predeclared endpoints (Bonferroni presentation), pointwise 95% trajectory intervals and shape-conditional persistence intervals. Those observed-outcome intervals supplement the pilot’s missing-outcome bounds. It also reports the real-minus-nonce interaction. Pass `--calibration-scores` with local validation scores for a secondary affect-versus-denotation contrast in units of their own validated acute response. The bootstrap conditions on those calibration scales and omits their estimation uncertainty, which confirmation should propagate from an independently rated panel. The simulation addresses prospective precision on stated assumptions.

The diagnostic code runs on published aggregate JSON independently of model downloads. The raw prompt logs and model weights are deliberately omitted from version control.

## Optional post-hoc diagnostics

The optional diagnostics reuse the historical audit’s pinned MiniLM encoder and HistWords COHA frequency table. Follow the [historical reproduction guide](../historical/README.md) to obtain the exact artifact versions. Add the historical Python dependencies in a compatible environment with llama-cpp-python installed. The diagnostics calculate the context-to-definition similarity margin, flag simple seed-fact mentions and audit the prompt boundary. They publish aggregate rows only.

```bash
python -m semantic_drift.contagion_diagnostics \
  --scores "$contagion_data/transmission/scores.json" --events "$contagion_data/transmission/events.jsonl" \
  --models "$contagion_models" --norms "$contagion_data/XANEW/Ratings_Warriner_et_al.csv" \
  --encoder historical/inputs/minilm --frequency historical/inputs/freqs.pkl \
  --out "$contagion_data/diagnostics.json"
```
