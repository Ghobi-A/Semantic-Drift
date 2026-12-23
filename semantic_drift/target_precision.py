"""How precisely can the registered tests answer the question? Simulated judges on the real passage structure.

No judge output is used. Labels fix how many targets and neighbours each passage has. A simulated judge copies a
neighbour's polarity onto a neutral target at a chosen rate and otherwise errs at random. Its skill varies between
passages, so errors inside one passage are correlated.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
import math
from pathlib import Path
import random
from statistics import NormalDist, mean, stdev

from .contagion_run import read_json, write_json
from .target_data import CONFIG, load_passages
from .target_metrics import CLASSES, OPPOSITE, ORDINAL, add, bootstrap, estimates, interval, passage_counts

CORRELATION = 0.2


def beta(rate, generator):
    if rate in (0, 1):
        return rate
    strength = 1 / CORRELATION - 1
    return generator.betavariate(rate * strength, (1 - rate) * strength)


def simulate(targets, accuracy, spill, generator):
    skill, pull = beta(accuracy, generator), beta(spill, generator)
    result = {}
    for t in targets:
        polar = [n for n in t["neighbours"] if n in OPPOSITE]
        if t["label"] == "neutral" and polar and generator.random() < pull:
            label = generator.choice(polar)
        elif generator.random() < skill:
            label = t["label"]
        else:
            label = generator.choice([c for c in CLASSES if c != t["label"]])
        # Jitter breaks ties at random without reordering different labels.
        result[t["id"]] = {"label": label, "score": ORDINAL[label] + generator.uniform(-0.4, 0.4)}
    return result


def spillover_error(rows):
    """Standard error of net spillover, treating each passage as one independent unit."""
    variance = 0.0
    for side in OPPOSITE:
        pairs = [(r["toward", side] - r["against", side], r["beside", side]) for r in rows if r["beside", side]]
        total = sum(n for _, n in pairs)
        rate = sum(d for d, _ in pairs) / total
        variance += len(pairs) / (len(pairs) - 1) * sum((d - rate * n) ** 2 for d, n in pairs) / total ** 2
    return math.sqrt(variance) / 2


def replicate(labels, size, accuracy, spill, seed):
    """One simulated study: net spillover, and concordance against an independent baseline-like judge."""
    generator = random.Random(seed)
    chosen = labels if size == len(labels) else generator.sample(labels, size)
    judge = [passage_counts(t, simulate(t, accuracy, spill, generator)) for t in chosen]
    other = [passage_counts(t, simulate(t, *BASELINE, generator)) for t in chosen]
    total = estimates(add(judge))
    gaps = [a["concordant"] - b["concordant"] for a, b in zip(judge, other)]
    return (total["net_spillover"], spillover_error(judge), mean(gaps), stdev(gaps) / math.sqrt(size),
            total["concordance"])


# Chosen to match the supervised baseline: 0.82 validation concordance and 0.08 net spillover.
BASELINE = (0.82, 0.08)
SPILLOVER = tuple((0.80, s) for s in (0.0, 0.03, 0.05, 0.08, 0.10, 0.15))
ACCURACY = tuple((a, 0.08) for a in (0.66, 0.72, 0.77, 0.82, 0.87, 0.92))


def scenario(pool, labels, size, setting, count, alpha, margin):
    accuracy, spill = setting
    found = list(pool.map(replicate, repeat(labels), repeat(size), repeat(accuracy), repeat(spill), range(count),
                          chunksize=25))
    strict, usual = NormalDist().inv_cdf(1 - alpha / 8), NormalDist().inv_cdf(0.975)
    return {
        "passages": size, "accuracy": accuracy, "true_net_spillover": spill,
        "mean_concordance": mean(f[4] for f in found), "mean_concordance_gap": mean(f[2] for f in found),
        "spillover_half_width_95": usual * mean(f[1] for f in found),
        "gap_half_width_95": usual * mean(f[3] for f in found),
        "power_spillover_differs_from_zero": mean(abs(f[0]) > strict * f[1] for f in found),
        "power_gap_differs_from_zero": mean(abs(f[2]) > strict * f[3] for f in found),
        "chance_upper_limit_below_margin": mean(f[0] + usual * f[1] < margin for f in found),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--replicates", type=int, default=1000)
    args = parser.parse_args()
    cfg = read_json(CONFIG)
    labels = [[{k: t[k] for k in ("id", "label", "neighbours")} for t in p["targets"]]
              for p in load_passages("mams-test", args.data)]
    margin = cfg["use_criteria"]["net_spillover_below"]
    with ProcessPoolExecutor() as pool:
        rows = {name: [scenario(pool, labels, size, s, args.replicates, cfg["alpha"], margin)
                       for size in (128, len(labels)) for s in settings]
                for name, settings in (("spillover", SPILLOVER), ("concordance", ACCURACY))}
    example = [passage_counts(t, simulate(t, 0.80, 0.10, random.Random(i))) for i, t in enumerate(labels)]
    low, high = interval([d["net_spillover"] for d in bootstrap({"x": example}, 2000, 1)["x"]])
    report = {
        "replicates": args.replicates, "within_passage_correlation": CORRELATION,
        "baseline_accuracy_and_spillover": BASELINE, "test_level_per_comparison": cfg["alpha"] / 4,
        "note": "Tests use the strictest Holm step, so power is a lower bound. Errors of the two methods are "
                "independent given the labels, which overstates the width of paired contrasts.",
        "formula_check": {"bootstrap_half_width": (high - low) / 2,
                          "formula_half_width": NormalDist().inv_cdf(0.975) * spillover_error(example)}, **rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, report)
    print(report["formula_check"])
    for row in rows["spillover"] + rows["concordance"]:
        print({k: round(v, 3) for k, v in row.items()})


if __name__ == "__main__":
    main()
