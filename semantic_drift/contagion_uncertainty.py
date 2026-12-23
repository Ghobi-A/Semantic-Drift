"""Hierarchical bootstrap for a future, adequately replicated scoring run."""

import argparse
from collections import defaultdict
from pathlib import Path


from .contagion_analysis import average, endpoints, measurement_retention, plain_contrast, signed_contrast
from .contagion_run import read_json, valence, write_json

PRIMARY_ENDPOINTS = {
    "affect": ("affect", "neutral"),
    "heldout_specific_vs_unrelated": ("heldout_target_minus_comparison", "unrelated"),
}


def bundles(rows, judge):
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(dict))))
    assigned = defaultdict(set)
    for row in rows:
        model = row.get("generator_id", "single_generator")
        tag = (row["concept"], model, row["lexicality"], row["replicate"])
        gen, arm = row["generation"], row["condition"]
        if (gen, arm) in assigned[tag]:
            raise ValueError(f"Duplicate row for design cell {tag}, generation {gen}, arm {arm}")
        assigned[tag].add((gen, arm))
        groups[tag[0]][tag[1:3]][tag[-1]][gen][arm] = {
            "outcomes": endpoints(row, judge), "unrelated_direction": row["unrelated_direction"],
        }
    if len(groups) < 8:
        raise ValueError("The sampling interval requires at least eight distinct concept clusters")
    strata = set(next(iter(groups.values())))
    generations = sorted({row["generation"] for row in rows})
    for concept in groups.values():
        if set(concept) != strata:
            raise ValueError("Missing generator or lexical strata")
        for replicates in concept.values():
            if len(replicates) < 2:
                raise ValueError("At least two independent replicate bundles per stimulus/generator")
            for bundle in replicates.values():
                if set(bundle) != set(generations) or any(set(arms) != {
                    "positive", "negative", "neutral", "denotational", "unrelated", "verbatim"
                } for arms in bundle.values()):
                    raise ValueError("Every assigned bundle needs all arm/generation rows, including missing")
    return groups, generations


def calibration_scales(validation_rows, judge):
    first = [row for row in validation_rows if row["repeat"] == 0]
    affect_groups = {
        category: average([valence(row["judges"][judge]["affect"]) for row in first if row["affect"] == category])
        for category in ("positive", "negative")
    }
    definition_groups = {
        category: average([row["judges"][judge]["denotation"]["original"] for row in first
                           if row["denotation"] == category and row["judges"][judge]["denotation"]])
        for category in ("original", "alternative")
    }
    if any(v is None for v in (*affect_groups.values(), *definition_groups.values())):
        raise ValueError("Both endpoints need scoring-scale anchors")
    scales = {
        "affect": (affect_groups["positive"] - affect_groups["negative"]) / 2,
        "denotation": definition_groups["original"] - definition_groups["alternative"],
    }
    if min(scales.values()) < .10:
        raise ValueError("Validation range is too small to standardize the endpoint")
    return scales


def difference(left, right, left_scale=1, right_scale=1):
    a, b = left["observed_estimate"], right["observed_estimate"]
    return {
        "observed_estimate": a / left_scale - b / right_scale if a is not None and b is not None else None,
        "complete_comparisons_by_side": [left["complete_comparisons"], right["complete_comparisons"]],
    }


def estimand(grouped, generations, calibration=None):
    results = {}
    for generation in generations:
        row = {}
        blocks = [bundle[generation] for _, bundle in grouped]
        for label, (outcome, comparator) in PRIMARY_ENDPOINTS.items():
            row[label] = signed_contrast(blocks, outcome, comparator)
        by_kind = {kind: [bundle[generation] for lexicality, bundle in grouped if lexicality == kind]
                   for kind in ("real", "nonce")}
        if all(by_kind.values()):
            row["real_minus_nonce_affect"] = difference(signed_contrast(by_kind["real"], "affect"),
                                                        signed_contrast(by_kind["nonce"], "affect"))
        if calibration:
            denotation = plain_contrast(blocks, "denotation", "neutral", "denotational", (0, 1))
            row["calibrated_affect_minus_denotation"] = difference(
                row["affect"], denotation, calibration["affect"], calibration["denotation"]
            )
        results[generation] = row
    return results


def hierarchical_bootstrap(rows, judge, draws, seed, calibration=None):
    import numpy as np

    groups, generations = bundles(rows, judge)
    keys = sorted(groups)
    all_bundles = [(lexicality, bundle) for concept in groups.values()
                   for (_, lexicality), cell in concept.items() for bundle in cell.values()]
    observed = estimand(all_bundles, generations, calibration)
    rng = np.random.default_rng(seed)
    distribution = defaultdict(list)
    geometric = []
    for _ in range(draws):
        sample = []
        for key in rng.choice(keys, size=len(keys), replace=True):
            for (_, lexicality), strata in groups[key].items():
                units = list(strata.values())
                sample.extend((lexicality, units[i]) for i in rng.integers(len(units), size=len(units)))
        result = estimand(sample, generations, calibration)
        for g, row in result.items():
            for endpoint, record in row.items():
                if record["observed_estimate"] is not None:
                    distribution[g, endpoint].append(record["observed_estimate"])
        retention = measurement_retention([observed_to_retention(g, result[g]) for g in generations], True)
        if retention["estimated"]:
            geometric.append(retention)
    for generation, row in observed.items():
        for label, estimate in row.items():
            samples = distribution[generation, label]
            alpha = .025 if generation == generations[-1] and label in PRIMARY_ENDPOINTS else .05
            estimate["percentile_interval"] = list(map(float, np.quantile(samples, [alpha / 2, 1 - alpha / 2]))) if samples else None
            estimate["valid_draws"] = len(samples)
    finite = measurement_retention([observed_to_retention(g, observed[g]) for g in generations], True)
    if finite["estimated"] and geometric:
        for metric in ("rho", "half_life"):
            values = [fit[metric] for fit in geometric if fit[metric] is not None]
            finite[f"{metric}_interval95"] = list(map(float, np.quantile(values, [.025, .975]))) if values else None
        finite["valid_shape_draws"] = len(geometric)
    return {"draws": draws, "seed": seed, "concept_clusters": len(keys), "outcomes": observed,
            "conditional_decay_fit": finite, "fixed_validation_scales": calibration}


def observed_to_retention(generation, row):
    return {"generation": generation, "affect": row["affect"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--validation-report", type=Path, required=True)
    parser.add_argument("--calibration-scores", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--judge", default="primary")
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=32355)
    args = parser.parse_args()
    if not read_json(args.validation_report)["confirmatory_measurement_gate"]:
        parser.error("The measurement gate is closed")
    if args.draws < 100:
        parser.error("At least 100 bootstrap draws are required")
    scales = calibration_scales(read_json(args.calibration_scores), args.judge) if args.calibration_scores else None
    write_json(args.out, hierarchical_bootstrap(read_json(args.scores), args.judge, args.draws, args.seed, scales))


if __name__ == "__main__":
    main()
