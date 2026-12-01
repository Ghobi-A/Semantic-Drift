"""Run the historical study and publish aggregate results only."""

import argparse
import json
import platform
from itertools import combinations
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .context import CONTEXT_METHODS, dwug_scores, gwsd_scores
from .embeddings import MiniLM, NEGATIVE, POSITIVE, affective_probes, static_scores
from .metrics import bootstrap_rows, partial_rank, spearman
from .sources import dwug, histwords, plain_pickle, read_gold, read_socialsent, read_warriner, sha256

STATIC_PRIMARY = "procrustes_6000"
STATIC_METRICS = (
    "released", "procrustes_2000", STATIC_PRIMARY, "procrustes_centered_6000",
    "procrustes_midfreq_2000", "neighbor_turnover",
)
DRIFT_METRICS = [*STATIC_METRICS, *(f"{m}_{kind}" for m in CONTEXT_METHODS for kind in ("apd", "contrast"))]
SEED = 71022


def rho(frame, x, y, rng, draws, covariates=()):
    data = frame[[x, y, *covariates]].dropna().to_numpy()

    def metric(rows):
        if covariates:
            return partial_rank(rows[:, 0], rows[:, 1], rows[:, 2:])
        return spearman(rows[:, 0], rows[:, 1])

    return bootstrap_rows(data, metric, rng, draws)


def absolute_delta(frame, key, delta):
    frame[f"{key}_delta"] = delta
    frame[f"{key}_abs"] = frame[f"{key}_delta"].abs()


def lookup_probe(state, scores, targets):
    index, _ = state
    return pd.Series({word: float(scores[index[word]]) for word in targets if word in index})


def affect_validation(gold, modern, probes, lexicons, rng, draws):
    scores_1830, scores_2000, scores_1850 = [probes[year] for year in (1830, 2000, 1850)]
    excluded_seeds = gold.index.intersection(POSITIVE + NEGATIVE)
    data = gold.drop(index=excluded_seeds)[["valence"]].join(modern.rename("warriner"))
    data["human_delta"] = data["warriner"] - data["valence"]
    data["social_1850"] = lexicons[1850]
    data["social_2000"] = lexicons[2000]
    data["social_delta"] = lexicons[2000] - lexicons[1850]
    comparisons = {
        "modern_norm_for_1830_level_baseline": ("warriner", "valence"),
        "social_1850_for_1830_level": ("social_1850", "valence"),
        "social_2000_for_modern_level": ("social_2000", "warriner"),
        "social_1850_to_2000_vs_cross_panel_change": ("social_delta", "human_delta"),
        "axis_1850_to_2000_vs_cross_panel_change": ("axis_delta_matched", "human_delta"),
        "ridge_1850_to_2000_vs_cross_panel_change": ("ridge_delta_matched", "human_delta"),
    }
    for method in ("axis", "ridge"):
        past, modern_pred = scores_1830[method], scores_2000[method]
        data[f"{method}_1830"] = past
        data[f"{method}_2000"] = modern_pred
        data[f"{method}_delta"] = modern_pred - past
        data[f"{method}_delta_matched"] = modern_pred - scores_1850[method]
        comparisons[f"{method}_1830_level"] = (f"{method}_1830", "valence")
        comparisons[f"{method}_2000_level"] = (f"{method}_2000", "warriner")
        comparisons[f"{method}_1830_to_2000_vs_cross_panel_change"] = (f"{method}_delta", "human_delta")
    shared = data.dropna(subset=["social_delta", "axis_delta_matched", "ridge_delta_matched", "human_delta"])
    return {
        "histemo_word_count": len(gold),
        "excluded_polarity_seed_count": len(excluded_seeds),
        "evaluated_word_count": len(data),
        "comparison": {
            name: rho(data, a, b, rng, draws) for name, (a, b) in comparisons.items()
        },
        "same_words_change": {
            method: rho(shared, column, "human_delta", rng, draws)
            for method, column in {
                "socialsent": "social_delta", "axis": "axis_delta_matched", "ridge": "ridge_delta_matched"
            }.items()
        },
    }


def frequency_matched(data):
    """Greedy non-replacement matching on POS, with a natural-log frequency caliper."""
    changed = data[data.changed == 1]
    stable = data[data.changed == 0]
    candidates = []
    for label, row in changed.iterrows():
        for other, control in stable[stable.pos == row.pos].iterrows():
            distance = abs(row.log_frequency - control.log_frequency)
            if distance <= 0.7:
                candidates.append((distance, label, other))
    used = set()
    pairs = []
    for distance, label, other in sorted(candidates):
        if label not in used and other not in used:
            pairs.append((label, other, distance))
            used.update((label, other))
    return pairs


def compare_windows(data, frequencies, year_pair, emb, probes, social, excluded, rng, draws):
    early_year, late_year = year_pair
    early, late = emb[early_year], emb[late_year]
    targets = data.lemma.tolist()
    scores, anchors = static_scores(early, late, early_year, late_year, frequencies, excluded, targets)
    frame = data.copy()
    for name, values in scores.items():
        frame[name] = frame.lemma.map(values)
    for method in ("axis", "ridge"):
        early_scores = frame.lemma.map(probes[early_year][method])
        late_scores = frame.lemma.map(probes[late_year][method])
        absolute_delta(frame, method, late_scores - early_scores)
    absolute_delta(frame, "social", frame.lemma.map(social[late_year] - social[early_year]))

    for year, label in ((early_year, "early"), (late_year, "late")):
        frame[f"log_{label}"] = frame.lemma.map(
            {word: np.log(frequencies.get(word, {}).get(year, np.nan))
             for word in targets if frequencies.get(word, {}).get(year, 0) > 0}
        )
    frame["log_frequency"] = (frame.log_early + frame.log_late) / 2
    frame["log_frequency_abs_shift"] = (frame.log_late - frame.log_early).abs()
    frame["frequency_turnover"] = frame["log_frequency_abs_shift"]
    for key in ("within", "overall"):
        frame[f"context_valence_{key}_abs"] = frame[f"context_valence_{key}"].abs()

    covariates = ["log_frequency", "log_frequency_abs_shift"]
    affect = ["social_abs", "axis_abs", "ridge_abs", "context_valence_overall_abs", "context_valence_within_abs"]
    predictions = [*DRIFT_METRICS, "frequency_turnover", *affect]
    matched = frequency_matched(frame)
    test = {
        "anchor_counts": anchors,
        "coverage": {column: int(frame[column].notna().sum()) for column in predictions},
        "graded_benchmark": {method: rho(frame, method, "graded", rng, draws) for method in predictions},
        "graded_frequency_adjusted": {
            method: rho(frame, method, "graded", rng, draws, covariates)
            for method in predictions if method != "frequency_turnover"
        },
        "graded_unadjusted_frequency_complete": {
            method: rho(frame.dropna(subset=covariates), method, "graded", rng, draws)
            for method in predictions
        },
        "relatedness_benchmark": {
            method: rho(frame, method, "human_relatedness", rng, draws)
            for method in [STATIC_PRIMARY, *(f"{m}_contrast" for m in CONTEXT_METHODS), *affect]
        },
        "frequency_dependence": {method: rho(frame, method, "log_frequency", rng, draws) for method in predictions},
        "alignment_agreement": {
            method: rho(frame, method, STATIC_PRIMARY, rng, draws)
            for method in STATIC_METRICS if method != STATIC_PRIMARY
        },
        "frequency_matched": {
            "pair_count": len(matched),
            "median_abs_log_frequency_gap": float(np.median([gap for _, _, gap in matched])) if matched else None,
            "changed_minus_stable": {},
        },
        "method_agreement": {},
        "bottom_vs_top_quartile": {},
    }
    focus = [STATIC_PRIMARY, *(f"{m}_contrast" for m in CONTEXT_METHODS), *affect]
    for a, b in combinations(focus, 2):
        test["method_agreement"][f"{a}__{b}"] = rho(frame, a, b, rng, draws)
    for a, b in combinations(("social_delta", "axis_delta", "ridge_delta", "context_valence_overall"), 2):
        paired = frame[[a, b]].dropna()
        test["method_agreement"][f"{a}__{b}"] = rho(frame, a, b, rng, draws)
        test["method_agreement"][f"{a}__{b}"]["opposite_sign"] = int((paired[a] * paired[b] < 0).sum())
    for method in affect:
        paired = frame[[method, "graded"]].dropna()
        affect_rank = paired[method].rank(pct=True)
        sense_rank = paired.graded.rank(pct=True)
        test["bottom_vs_top_quartile"][method] = {
            "n": len(paired), "affect_high_sense_low": int(((affect_rank > .75) & (sense_rank <= .25)).sum()),
            "sense_high_affect_low": int(((sense_rank > .75) & (affect_rank <= .25)).sum()),
        }
    for method in [STATIC_PRIMARY, *(f"{m}_contrast" for m in CONTEXT_METHODS), *affect]:
        differences = np.array([frame.at[x, method] - frame.at[y, method] for x, y, _ in matched])
        test["frequency_matched"]["changed_minus_stable"][method] = bootstrap_rows(
            differences[np.isfinite(differences)], np.median, rng, draws
        )
    test["paired_benchmark_differences"] = {}
    for a, b in (
        ("minilm_contrast", "tfidf_contrast"), ("pooled_sgns_apd", "pooled_sgns_contrast"),
        ("minilm_contrast", "social_abs"), ("minilm_contrast", "axis_abs"),
        ("minilm_contrast", "ridge_abs"), ("minilm_contrast", "context_valence_within_abs"),
    ):
        cohort = frame[[a, b, "graded"]].dropna()
        test["paired_benchmark_differences"][f"{a}__{b}"] = bootstrap_rows(
            cohort, lambda rows: spearman(rows[:, 0], rows[:, 2]) - spearman(rows[:, 1], rows[:, 2]),
            rng, draws,
        )
    return test


def resample_check(primary, resampled, rng, draws):
    resampled["context_valence_within_abs"] = resampled.context_valence_within.abs()
    paired = primary.join(resampled, how="inner", lsuffix="_main", rsuffix="_resampled")
    return {
        "targets": len(resampled),
        "shared_targets": len(paired),
        "uses": int(resampled.n_uses.sum()),
        "usable_human_edges": int(resampled.n_edges.sum()),
        "cross_release_agreement": {
            measure: rho(paired, f"{measure}_main", f"{measure}_resampled", rng, draws)
            for measure in ("graded", "human_relatedness", *(f"{m}_contrast" for m in CONTEXT_METHODS))
        },
        "within_resampled_graded_benchmark": {
            measure: rho(resampled, measure, "graded", rng, draws)
            for measure in [*(f"{m}_contrast" for m in CONTEXT_METHODS), "context_valence_within_abs"]
        },
    }


def contextual_diagnostics(data, rng, draws):
    return {
        "targets": len(data),
        "uses": int(data.n_uses.sum()),
        "usable_human_edges": int(data.n_edges.sum()),
        "binary_stable": int((data.changed == 0).sum()),
        "binary_changed": int((data.changed == 1).sum()),
        "zero_graded_change": int((data.graded == 0).sum()),
        "human_graded_vs_pair_contrast": rho(data, "graded", "human_relatedness", rng, draws),
        "wic_macro_spearman": {
            method: bootstrap_rows(data[f"{method}_wic"].dropna(), np.mean, rng, draws)
            for method in CONTEXT_METHODS
        },
        "minilm_genre_preserving_null": {
            "n": len(data), "permutations_per_target": 199,
            "nominal_p_lt_05": int((data.minilm_genre_placebo_p < 0.05).sum()),
            "stable_nominal_p_lt_05": int(((data.changed == 0) & (data.minilm_genre_placebo_p < 0.05)).sum()),
        },
        "context_valence": {
            "contexts_with_lexical_valence": int(data.n_lexical_uses.sum()),
            "usable_target_count": int(data.context_valence_within.notna().sum()),
            "within_stratified_permutation_nominal_p_lt_05": int((data.within_valence_permutation_p < 0.05).sum()),
            "within_stratified_permutation_stable_nominal_p_lt_05": int(
                ((data.changed == 0) & (data.within_valence_permutation_p < 0.05)).sum()
            ),
            "coverage_median": bootstrap_rows(data.context_valence_coverage, np.median, rng, draws),
            "within_overall_spearman": rho(data, "context_valence_within", "context_valence_overall", rng, draws),
            "within_mean_abs": bootstrap_rows(data.context_valence_within.dropna().abs(), np.mean, rng, draws),
            "paired_abs_within_minus_overall": bootstrap_rows(
                (data.context_valence_within.abs() - data.context_valence_overall.abs()).dropna(),
                np.mean, rng, draws,
            ),
            "overall_mean_abs": bootstrap_rows(
                data.loc[data.context_valence_within.notna(), "context_valence_overall"].abs(), np.mean, rng, draws
            ),
        },
    }


def run(inputs, draws, progress=print):
    files = {
        "histwords": inputs / "coha-word_sgns.zip", "frequency": inputs / "freqs.pkl",
        "dwug": inputs / "dwug_en.zip", "dwug_resampled": inputs / "dwug_en_resampled.zip",
        "gwsd": inputs / "gwsd_dataset.jsonl",
        "histemo": inputs / "HistEmo/historical_gold_lexicons/goldEN.vad",
        "warriner": inputs / "XANEW/Ratings_Warriner_et_al.csv",
        "minilm_model": inputs / "minilm/model.onnx", "minilm_tokenizer": inputs / "minilm/tokenizer.json",
    }
    directory = inputs / "shifterator/shifterator/lexicons/SocialSent-historical"
    manifest = {key: sha256(path) for key, path in files.items()}
    manifest["socialsent"] = {path.stem: sha256(path) for path in sorted(directory.glob("*.tsv"))}
    gold = read_gold(files["histemo"])
    modern = read_warriner(files["warriner"])
    social = read_socialsent(directory)
    targets = {row["lemma"].rsplit("_", 1)[0] for row, *_ in dwug(files["dwug"])}
    excluded = targets.union(gold.index, POSITIVE, NEGATIVE)
    with files["frequency"].open("rb") as f:
        frequencies = plain_pickle(f)
    rng = np.random.default_rng(SEED)

    progress("Loading historical vectors and constructing affective probes")
    emb = {year: histwords(files["histwords"], year) for year in (1830, 1850, 1860, 1990, 2000)}
    probes = {}
    training_words = {}
    for year, state in emb.items():
        scores, training_words[str(year)] = affective_probes(state, modern, excluded)
        probes[year] = {key: lookup_probe(state, vector, excluded) for key, vector in scores.items()}
    result = {
        "run": {
            "seed": SEED, "bootstrap_draws": draws, "input_sha256": manifest,
            "python": platform.python_version(),
            "packages": {name: version(name) for name in
                         ("numpy", "pandas", "scipy", "scikit-learn", "onnxruntime", "tokenizers")},
            "ridge_training_word_counts": training_words,
            "overlap_dwug_histemo_lemmas": len(targets.intersection(gold.index)),
        },
        "affective_validation": affect_validation(gold, modern, probes, social, rng, draws),
    }
    progress("Scoring DWUG historical usage pairs and period contrasts")
    minilm = MiniLM(inputs / "minilm")
    data = dwug_scores(files["dwug"], emb[1990], minilm, modern, rng)
    result["dwug_diagnostics"] = contextual_diagnostics(data, rng, draws)
    progress("Running endpoint, alignment, frequency and method sensitivity checks")
    result["dwug_windows"] = {
        f"{early}_{late}": compare_windows(
            data, frequencies, (early, late), emb, probes, social, excluded, rng, draws
        )
        for early, late in ((1850, 1990), (1860, 2000))
    }
    progress("Scoring genuine OED usages and the separate Janus GWSD comparison")
    result["gwsd"] = gwsd_scores(files["gwsd"], emb[1990], minilm, rng, draws)
    progress("Checking the independently annotated DWUG resample")
    resampled_root = "dwug_en_resampled"
    original_ids = {
        (item["lemma"], row["identifier"]) for item, uses, *_ in dwug(files["dwug"]) for row in uses
    }
    resampled = dwug_scores(
        files["dwug_resampled"], emb[1990], minilm, modern, rng, root=resampled_root
    )
    use_disjoint = dwug_scores(
        files["dwug_resampled"], emb[1990], minilm, modern, rng, root=resampled_root,
        excluded_usage_ids=original_ids,
    )
    result["dwug_resampling"] = {
        "shared_usage_ids": int(resampled.n_uses.sum() - use_disjoint.n_uses.sum()),
        "official_resample": resample_check(data, resampled, rng, draws),
        "excluding_shared_usage_ids": resample_check(data, use_disjoint, rng, draws),
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path("historical/inputs"))
    parser.add_argument("--output", type=Path, default=Path("historical/results/metrics.json"))
    parser.add_argument("--draws", type=int, default=2000)
    args = parser.parse_args()
    if args.draws < 1:
        parser.error("--draws must be positive")
    with threadpool_limits(limits=3):
        result = run(args.inputs, args.draws, lambda message: print(message, flush=True))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote aggregate results to {args.output}")


if __name__ == "__main__":
    main()
