# Historical English study

[Research report](REPORT.md) · [Aggregate metrics](results/metrics.json) · [Benchmark figure](results/dwug_benchmark.png)

This observational track compares historical affect and sense-change measures on published data. The experimental unit here is an existing lexical target or usage, depending on the benchmark. The human transmission and computational v0.2 protocols have distinct experimental units, data and questions.

## Sources and use terms

| Input used | Provenance and access verified in this study | Licence and measurement constraints |
| --- | --- | --- |
| SocialSent frequent-word lexicons | Hamilton et al. 2016. All 16 decade files (1850s–2000s) retrieved from the Shifterator copy at the revision below after the Stanford site returned HTTP 503. The TSVs contain rounded released-style word scores and omit original uncertainty fields. The official project page identifies the upstream frequent-word lexicons as COHA-derived. [Paper](https://aclanthology.org/D16-1057/) · [Official data description](https://nlp.stanford.edu/projects/socialsent/) · [Pinned copy](https://github.com/ryanjgallagher/shifterator/tree/8d74d74a94b5a046928f99ba076ff4fac74dd2c4/shifterator/lexicons/SocialSent-historical) | PDDL 1.0 for the Stanford data. The public copy covers roughly the most frequent 5,000 non-stopwords per decade. Graph-propagated scores depend on polarity seeds, corpus and changing vocabulary. Archival copy and upstream archive byte identity could not be verified. |
| HistEmo English gold | Hellrich, Buechel and Hahn 2019. The pinned authors' repository has 100 expert-rated 1830s English words and provides valence, arousal and dominance. Only valence is used. [Paper](https://aclanthology.org/W19-2501/) · [Pinned data directory](https://github.com/JULIELab/HistEmo/tree/b1f296ab88c5f46dba89ed9f102f82e94f9bdfdb/historical_gold_lexicons) | Publicly accessible with a citation instruction. The repository and gold directory specify no explicit reuse licence. The ratings remain local. The experts retrospectively estimated 1830s affect. The targets are frequent content words, with no same-rater repeated historical waves. |
| HistWords COHA surface-form SGNS and frequencies | Hamilton, Leskovec and Jurafsky 2016. Author-hosted SGNS archive and the frequency member of the full COHA-word release. The latter contains corpus-relative frequencies, not position in the vector vocabulary. [Paper](https://aclanthology.org/P16-1141/) · [Project and terms](https://nlp.stanford.edu/projects/histwords/) · [Stanford archives](https://snap.stanford.edu/historical_embeddings/) | Stanford lists PDDL 1.0 for these derived data. The licence refers to the released vectors and statistics. Historical genres, surface forms, frequency effects and alignment choices matter. |
| DWUG English v3.0.0 | Schlechtweg et al., Zenodo record 14028531. Two CCOHA periods, 1810–1860 and 1960–2010. The release provides usage-pair human ratings, inferred sense clusters and change summaries. [Versioned record](https://zenodo.org/records/14028531) · [Original method](https://aclanthology.org/2021.emnlp-main.567/) · [Extension](https://aclanthology.org/2024.emnlp-main.796/) | The record lists CC BY-ND 4.0 and explicitly prohibits republication and redistribution. Keep the source, text, labels, graph and usage-level predictions local. Broad usage relatedness includes possible effects of affect, topic and register. |
| DWUG English Resampled v1.0.0 | Fifteen targets resampled and reannotated from the same source corpora. Used as a within-corpus replication check. [Versioned record](https://zenodo.org/records/14025941) | CC BY-ND 4.0 in the record metadata. The underlying release stays local. Shared corpus gives no across-corpus validation. |
| GWSD v1 | Cassotti and Tahmasebi 2025, Zenodo record 14974455. OED examples and sense definitions with crowdsourced relatedness ratings. The separately reported Janus stratum consists of generated examples conditioned on definitions. [Versioned record](https://zenodo.org/records/14974455) · [Paper](https://aclanthology.org/2025.tacl-1.32/) | Zenodo API metadata lists CC BY 4.0. The study releases only aggregates and retains dictionary material locally. This benchmark tests usage-to-definition relatedness. A selected dictionary example is unsuitable for estimating a historical frequency trajectory. |
| Warriner norms | Warriner, Kuperman and Brysbaert 2013. English modern valence, obtained from the pinned XANEW repository. [Paper](https://doi.org/10.3758/s13428-012-0314-x) · [Mirror and original terms](https://github.com/JULIELab/XANEW) | The mirror records CC BY-NC-ND 3.0 for the original norms. The ratings remain local. The modern panel and HistEmo experts differ. |
| all-MiniLM-L6-v2 | Pinned public ONNX model and tokenizer for the contextual baseline. [Model card and training sources](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | Apache 2.0. General sentence encoder. Direct benchmark-label training is undocumented and historical text overlap remains possible. |

The repository holds code, documentation, hashes, aggregate metrics and figures. The root MIT licence applies to project code.

## Reproduce

Use Python 3.11 or newer and install the isolated historical dependencies. The published run used Python 3.12.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r historical/requirements.txt

study_inputs=historical/inputs
mkdir -p "$study_inputs/minilm"

curl -fL https://zenodo.org/records/14028531/files/dwug_en.zip -o "$study_inputs/dwug_en.zip"
curl -fL https://zenodo.org/records/14025941/files/dwug_en_resampled.zip -o "$study_inputs/dwug_en_resampled.zip"
curl -fL https://zenodo.org/records/14974455/files/gwsd_dataset.jsonl -o "$study_inputs/gwsd_dataset.jsonl"
curl -fL https://snap.stanford.edu/historical_embeddings/coha-word_sgns.zip -o "$study_inputs/coha-word_sgns.zip"
python -m historical.fetch_frequency --output "$study_inputs/freqs.pkl"

git clone https://github.com/JULIELab/HistEmo.git "$study_inputs/HistEmo"
git -C "$study_inputs/HistEmo" checkout b1f296ab88c5f46dba89ed9f102f82e94f9bdfdb
git clone https://github.com/JULIELab/XANEW.git "$study_inputs/XANEW"
git -C "$study_inputs/XANEW" checkout 87a6d970161accd70f8856ae3d8795d54c89938e
git clone https://github.com/ryanjgallagher/shifterator.git "$study_inputs/shifterator"
git -C "$study_inputs/shifterator" checkout 8d74d74a94b5a046928f99ba076ff4fac74dd2c4

model_url=https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41
curl -fL "$model_url/tokenizer.json" -o "$study_inputs/minilm/tokenizer.json"
curl -fL "$model_url/onnx/model.onnx" -o "$study_inputs/minilm/model.onnx"

python -m historical.run
python -m historical.plot
```

If the Stanford host disables byte ranges, download [the full COHA-word archive](https://snap.stanford.edu/historical_embeddings/coha-word.zip) and extract just `coha-word/freqs.pkl` to the input directory. The frequency downloader validates that extracted member against its SHA-256. The complete input hashes, analysis seed, bootstrap count and package versions are also in [metrics.json](results/metrics.json). The plots rebuild from that JSON without corpus access. CPU runs take several minutes. Run `python -m unittest historical.test_methods -v` for the historical checks. The human-track tests use `python -m unittest discover -s tests -v`.
