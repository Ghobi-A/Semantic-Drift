"""Aggregate validation, descriptive pilot contrasts and confirmatory precision simulation."""

import argparse
from collections import Counter, defaultdict
from itertools import combinations
import math
from pathlib import Path
from statistics import mean, stdev

from .contagion_run import read_json, valence, write_json


def average(values):
    kept = [v for v in values if v is not None]
    return mean(kept) if kept else None


def option(scores):
    return max(scores, key=scores.get) if scores else None


def proportion(values):
    return float(mean(values)) if values else None


def kappa(left, right):
    pairs = [(a, b) for a, b in zip(left, right) if a is not None and b is not None]
    if not pairs:
        return None
    a, b = map(Counter, zip(*pairs))
    expected = sum(a[x] * b[x] for x in a) / len(pairs) ** 2
    observed = mean(float(x == y) for x, y in pairs)
    return (observed - expected) / (1 - expected) if expected < 1 else None


def validation_report(args):
    rows = read_json(args.input)
    freeze = read_json(args.accounting)["freeze_sha256"]
    cfg = read_json(args.config)
    first = sorted((r for r in rows if r["repeat"] == 0), key=lambda r: r["id"])
    second = {r["id"]: r for r in rows if r["repeat"] == 1}
    out = {"freeze_sha256": freeze, "items": len(first), "judge_evaluations": len(rows),
           "criteria": cfg["measurement_gates"], "judges": {}}
    raw = {}
    for judge in ("primary", "sensitivity"):
        def response(row, instrument):
            return option(row["judges"][judge][instrument])

        raw[judge] = [(response(row, "affect"), response(row, "denotation")) for row in first]
        affect_recall = {
            label: proportion([response(row, "affect") == label for row in first if row["affect"] == label])
            for label in ("negative", "neutral", "positive")
        }
        definition_recall = {
            label: proportion([response(row, "denotation") == label for row in first if row["denotation"] == label])
            for label in ("original", "alternative")
        }
        metrics = {
            "affect_balanced_accuracy": average(affect_recall.values()),
            "affect_direction_accuracy": average([affect_recall["positive"], affect_recall["negative"]]),
            "neutral_specificity": affect_recall["neutral"],
            "definition_balanced_accuracy": average(definition_recall.values()),
            "repeat_class_agreement": proportion([
                response(r, "affect") is not None and response(r, "affect") == response(second[r["id"]], "affect")
                for r in first
            ]),
        }
        out["judges"][judge] = {
            **metrics, "affect_recall": affect_recall, "definition_recall": definition_recall,
            "affect_class_counts": dict(Counter(response(r, "affect") or "missing" for r in first)),
            "emotional_elsewhere_specificity": proportion([
                response(r, "affect") == "neutral" for r in first if r["kind"] == "emotional_elsewhere"
            ]),
            "mean_repeat_absolute_valence_change": average([
                abs(valence(r["judges"][judge]["affect"]) - valence(second[r["id"]]["judges"][judge]["affect"]))
                for r in first if r["judges"][judge]["affect"] and second[r["id"]]["judges"][judge]["affect"]
            ]),
            "passed": all(metrics[key] is not None and metrics[key] >= minimum
                          for key, minimum in cfg["measurement_gates"].items()),
        }
    out["cross_family_kappa"] = {
        label: kappa(*[[pair[index] for pair in raw[judge]] for judge in ("primary", "sensitivity")])
        for index, label in enumerate(("affect", "denotation"))
    }
    out["confirmatory_measurement_gate"] = all(r["passed"] for r in out["judges"].values())
    return out


def prob(rating, label):
    return rating.get(label) if rating else None


def endpoints(row, role):
    shared = {
        "affect": None, "passage_tone": None, "denotation": None, "heldout_target": None, "heldout_comparison": None,
        "heldout_target_minus_comparison": None, "heldout_without_literal_overlap": None,
        "heldout_target_denotation": None, "lexical_context": None,
    }
    if row["status"] != "ok":
        return shared
    judge = row["judges"].get(role, {})
    shared.update(affect=valence(judge.get("affect")), passage_tone=valence(judge.get("tone")),
                  denotation=prob(judge.get("denotation"), "original"), lexical_context=row["lexical"]["score"])
    probes = {probe["role"]: probe for probe in row.get("probes", []) if probe["status"] == "ok"}
    predictions = {
        key: valence(probe["judges"].get(role, {}).get("affect")) for key, probe in probes.items()
    }
    tar, comp = predictions.get("target"), predictions.get("comparison")
    target = probes.get("target", {})
    shared["heldout_target"] = tar
    shared["heldout_comparison"] = comp
    shared["heldout_target_denotation"] = prob(target.get("judges", {}).get(role, {}).get("denotation"), "original")
    if tar is not None and comp is not None:
        gap = tar - comp
        shared["heldout_target_minus_comparison"] = gap
        if not any(probe["shared_source_4gram"] for probe in probes.values()):
            shared["heldout_without_literal_overlap"] = gap
    return shared


def signed_contrast(blocks, key, comparator="neutral"):
    """Average polarity-signed within-stimulus differences, with bounded missingness."""
    values, lower, upper = [], [], []
    for block in blocks:
        control_condition = block[comparator]
        directions = {"positive": 1, "negative": -1}
        if comparator == "unrelated":
            directions = {control_condition["unrelated_direction"]:
                          1 if control_condition["unrelated_direction"] == "positive" else -1}
        bound = 2 if key.startswith("heldout_") and (
            key.endswith("minus_comparison") or key.endswith("literal_overlap")
        ) else 1
        for direction, sign in directions.items():
            a, b = block[direction]["outcomes"][key], control_condition["outcomes"][key]
            a = a * sign if a is not None else None
            b = b * sign if b is not None else None
            if a is not None and b is not None:
                values.append(a - b)
            lower.append((a if a is not None else -bound) - (b if b is not None else bound))
            upper.append((a if a is not None else bound) - (b if b is not None else -bound))
    return {"observed_estimate": average(values), "complete_comparisons": len(values),
            "intended_comparisons": len(lower), "all_assigned_bounds": [average(lower), average(upper)]}


def plain_contrast(blocks, key, left, right, score_limits):
    values, lower, upper = [], [], []
    low, high = score_limits
    for block in blocks:
        a, b = (block[arm]["outcomes"][key] for arm in (left, right))
        if a is not None and b is not None:
            values.append(a - b)
        lower.append((low if a is None else a) - (high if b is None else b))
        upper.append((high if a is None else a) - (low if b is None else b))
    return {"observed_estimate": average(values), "complete_comparisons": len(values),
            "intended_comparisons": len(lower), "all_assigned_bounds": [average(lower), average(upper)]}


def trajectory(rows, role, populations):
    results = {}
    for name in populations:
        per_generation = defaultdict(lambda: defaultdict(dict))
        for row in rows:
            if name == "all" or row["lexicality"] == name:
                block = (row["concept"], row["lexicality"], row["replicate"])
                per_generation[row["generation"]][block][row["condition"]] = {
                    "outcomes": endpoints(row, role), "unrelated_direction": row["unrelated_direction"],
                }
        results[name] = []
        for gen, by_block in sorted(per_generation.items()):
            blocks = list(by_block.values())
            summary = {key: signed_contrast(blocks, key) for key in endpoints({"status": "missing"}, role)
                       if "denotation" not in key}
            summary["heldout_specific_vs_unrelated"] = signed_contrast(
                blocks, "heldout_target_minus_comparison", "unrelated"
            )
            for key in ("denotation", "heldout_target_denotation"):
                summary[f"{key}_injection"] = plain_contrast(blocks, key, "neutral", "denotational", (0, 1))
                for arm in ("positive", "negative"):
                    summary[f"{key}_{arm}_loss"] = plain_contrast(blocks, key, "neutral", arm, (0, 1))
            for arm in ("positive", "negative"):
                summary[f"affect_{arm}"] = plain_contrast(blocks, "affect", arm, "neutral", (-1, 1))
            results[name].append({"generation": gen, **summary})
    return results


def measurement_retention(trajectory_rows, eligible):
    import numpy as np
    from scipy.optimize import least_squares

    values = trajectory_rows[1:]
    y = [row["affect"]["observed_estimate"] for row in values]
    if (not eligible or len(y) < 4 or any(value is None for value in y) or abs(y[0]) < .10
            or any(value * y[0] <= 0 for value in y) or abs(y[-1]) >= abs(y[0])):
        return {"estimated": False, "reason": "Gate failure, weak acquisition, missing trajectory, reversal or no attenuation"}
    t = np.arange(len(y))
    fit = least_squares(lambda p: p[0] * p[1] ** t - y, [y[0], .8], bounds=([-2, 0], [2, 1]))
    a, rho = map(float, fit.x)
    rms = float(np.sqrt(np.mean(fit.fun ** 2)))
    plateau = float(np.sqrt(np.mean((np.mean(y) - y) ** 2)))
    return {"estimated": True, "amplitude": a, "rho": rho, "fit_rmse": rms, "constant_rmse": plateau,
            "half_life": math.log(.5) / math.log(rho) if 0 < rho < 1 and rms < plateau else None,
            "signed_cumulative_observed": float(sum(y)), "observed_terminal_retention": y[-1] / y[0]}


def aggregate_run(args):
    rows = read_json(args.input)
    account = read_json(args.accounting)
    runs = defaultdict(list)
    for row in rows:
        runs[row["chain"]].append(row)
    report = {
        "freeze_sha256": account["freeze_sha256"], "measurement_passed": account["measurement_passed"],
        "chains": len(runs), "chain_generations": len(rows), "accounting": account,
        "assigned": dict(Counter(r[0]["condition"] for r in runs.values())),
        "attrition": {}, "probes": {}, "scores": {},
    }
    for condition in report["assigned"]:
        subset = [r for r in rows if r["condition"] == condition]
        report["attrition"][condition] = {
            str(g): dict(Counter(r["status"] for r in subset if r["generation"] == g))
            for g in sorted({r["generation"] for r in subset})
        }
    probe_records = [(r, p) for r in rows for p in r.get("probes", [])]
    for role in ("target", "comparison"):
        probes = [p for _, p in probe_records if p["role"] == role]
        report["probes"][role] = {"statuses": dict(Counter(p["status"] for p in probes)),
                                  "literal_overlap_count": sum(p.get("shared_source_4gram", False) for p in probes)}
    scores = trajectory(rows, "primary", ("all", "real", "nonce"))
    report["scores"] = scores
    sensitivity = trajectory(rows, "sensitivity", ("all",))["all"]
    report["sensitivity_generations"] = [s for s in sensitivity if s["generation"] in (0, 1, max(r["generation"] for r in rows))]
    report["persistence"] = measurement_retention(scores["all"], account["measurement_passed"])
    return report


def precision():
    import numpy as np
    from scipy.stats import t

    rng = np.random.default_rng(5157)
    results = []
    draws = 4000
    generators = 2
    arms = 6
    criterion = .025 / 2
    for stimuli, chains in [(12, 4), (20, 6), (24, 8), (32, 8), (40, 12)]:
        for effect, sd, heterogeneity, attrition in (
            (.25, .6, .15, .10), (.18, .8, .25, .25), (.10, .8, .30, .35),
        ):
            # A matched direction/control difference within a stimulus. The
            # two generators are fixed and averaged, with shared stimulus effects.
            pairs = rng.binomial(chains * generators, (1 - attrition) ** 2, size=(draws, stimuli))
            theta = rng.normal(effect, heterogeneity, size=(draws, stimuli))
            noise = rng.normal(size=(draws, stimuli)) * sd * np.sqrt(2 / np.maximum(pairs, 1))
            sample = np.where(pairs > 0, theta + noise, np.nan)
            effective = np.sum(pairs > 0, axis=1)
            means = np.nanmean(sample, axis=1)
            se = np.nanstd(sample, axis=1, ddof=1) / np.sqrt(effective)
            radius = t.ppf(1 - criterion, effective - 1) * se
            results.append({
                "stimuli_total_balanced_lexicality": stimuli, "replicates_per_arm_stimulus_generator": chains,
                "total_chains": stimuli * chains * generators * arms, "generators": generators,
                "effect": effect, "within_arm_sd": sd, "stimulus_effect_sd": heterogeneity,
                "per_arm_attrition": attrition, "power_observed_assuming_independent_attrition":
                float(np.mean((means - radius > 0) | (means + radius < 0))),
                "median_ci_half_width": float(np.median(radius)),
            })
    return {"draws": draws, "seed": 5157, "familywise_alpha_2_endpoints": 0.05, "scenarios": results}


def figures(validation, pilot, directory):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory.mkdir(parents=True, exist_ok=True)
    colors = ("#1C625D", "#A34F25", "#274C73", "#785595")
    criteria = validation["criteria"]
    keys = list(criteria)
    positions = range(len(keys))
    labels = ["Affect balanced accuracy", "Affect direction", "Neutral specificity",
              "Definition balanced accuracy", "Repeat class agreement"]
    fig, axis = plt.subplots(figsize=(8, 4), layout="constrained")
    for index, judge in enumerate(validation["judges"]):
        axis.scatter([validation["judges"][judge][key] for key in keys],
                     [p + (index - .5) * .22 for p in positions], color=colors[index],
                     label={"primary": "SmolLM2", "sensitivity": "Qwen 2.5"}[judge])
    axis.scatter(list(criteria.values()), list(positions), color="#444", marker="|", s=180, label="Frozen threshold")
    axis.set(yticks=list(positions), yticklabels=labels, xlim=(-.05, 1.05), xlabel="Proportion",
             title="Measurement validation on planted examples")
    axis.invert_yaxis()
    axis.legend(loc="lower center", bbox_to_anchor=(.5, -.34), ncols=3, frameon=False)
    fig.savefig(directory / "measurement-validation.png", dpi=170)
    plt.close(fig)
    if pilot is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    rows = pilot["scores"]["all"]
    for axis, keys, title in (
        (axes[0], ("affect", "heldout_target_minus_comparison", "heldout_specific_vs_unrelated"),
         "Passage and held-out affect"),
        (axes[1], ("denotation_injection", "heldout_target_denotation_injection"),
         "Loss of original denotation"),
    ):
        for index, key in enumerate(keys):
            series = [(r["generation"], r[key]["observed_estimate"]) for r in rows]
            axis.plot([g for g, _ in series], [value if value is not None else float("nan") for _, value in series],
                      "o-", color=colors[index], label=key.replace("_", " "))
        axis.axhline(0, color="#888", linewidth=.7)
        axis.set(xlabel="Generation (G1 is conditioned)", title=title)
        axis.legend(frameon=False, loc="best", fontsize=7)
    fig.suptitle("Exploratory pilot · observed scores from instruments under validation", fontweight="bold")
    fig.savefig(directory / "pilot-trajectories.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("validation", "transmission", "precision", "figures"))
    parser.add_argument("--input", type=Path)
    parser.add_argument("--accounting", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/contagion-pilot.json"))
    parser.add_argument("--validation-report", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.stage == "figures":
        figures(read_json(args.validation_report), read_json(args.input) if args.input else None, args.out)
    else:
        action = {"validation": lambda: validation_report(args), "transmission": lambda: aggregate_run(args),
                  "precision": precision}[args.stage]
        write_json(args.out, action())


if __name__ == "__main__":
    main()
