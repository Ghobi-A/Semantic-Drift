"""Turn saved predictions into the registered report."""

import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path

from .contagion_analysis import kappa
from .contagion_run import read_json, write_json
from .target_data import CONFIG, check_freeze, load_passages
from .target_metrics import (
    READINGS, add, bootstrap, estimates, holm, interval, order_effects, p_value, passage_counts, taxonomy,
)


def load_runs(directory, source):
    runs = {}
    for path in sorted(directory.glob(f"{source}.*.json")):
        run = read_json(path)
        if run["source"] != source or run.get("limit"):
            raise ValueError(f"{path} is a partial run or belongs to another source")
        name = run["method"] if run["prompt"] is None else f"{run['method']}/{run['prompt']}"
        runs[name] = run
    if not runs:
        raise ValueError(f"No {source} predictions in {directory}")
    return runs


def label_unseen(passages, labels):
    """Keep passages in which raters agreed on every target, so that no neighbour's label is unknown."""
    kept = []
    for entry in passages:
        found = [labels[t["id"]] for t in entry["targets"]]
        if None not in found:
            kept.append({**entry, "targets": [
                {**t, "label": found[j], "neighbours": found[:j] + found[j + 1:]}
                for j, t in enumerate(entry["targets"])]})
    return kept


def missing(run, targets):
    answers = [r for t in targets for r in run["items"][t["id"]]]
    return sum(r.get("probabilities") is None and r.get("label") is None for r in answers) / len(answers)


def outcomes(run, targets, reading):
    return {t["id"]: READINGS[reading](run["items"][t["id"]]) for t in targets}


def tests(family, judges, points, draws, reading, baseline, alpha):
    """Two questions per judge, adjusted together with Holm's method."""
    rows = {}
    for judge in judges:
        name, reference = f"{judge}|{reading}", f"{baseline}|{reading}"
        spill = [d["net_spillover"] for d in draws[name]]
        gap = [a["concordance"] - b["concordance"] for a, b in zip(draws[name], draws[reference])]
        rows[f"{judge}: net spillover"] = {
            "estimate": points[name]["net_spillover"], "interval_95": interval(spill), "p": p_value(spill)}
        rows[f"{judge}: concordance minus {baseline}"] = {
            "estimate": points[name]["concordance"] - points[reference]["concordance"],
            "interval_95": interval(gap), "p": p_value(gap)}
    for name, adjusted in holm({k: v["p"] for k, v in rows.items()}).items():
        rows[name].update(p_holm=adjusted, reject=adjusted <= alpha)
    return {"family": family, "reading": reading, "tests": rows}


def usable(judge, reading, points, draws, orders, baseline, criteria):
    """All registered conditions for using a judge as an instrument."""
    name, reference = f"{judge}|{reading}", f"{baseline}|{reading}"
    point = points[name]
    gap = interval([a["concordance"] - b["concordance"] for a, b in zip(draws[name], draws[reference])])
    checks = {key: point[key] >= criteria[key] for key in ("balanced_accuracy", "direction_accuracy", "neutral_recall")}
    checks["order_agreement"] = orders["order_agreement"] >= criteria["order_agreement"]
    checks["net_spillover"] = interval([d["net_spillover"] for d in draws[name]])[1] < criteria["net_spillover_below"]
    checks["beats_baseline"] = gap[0] > 0
    return {"checks": checks, "usable": all(checks.values())}


def analyse(passages, runs, cfg, source):
    targets = [t for p in passages for t in p["targets"]]
    judges = {n: r for n, r in runs.items() if r["kind"] != "baseline"}
    for name, run in runs.items():
        if absent := {t["id"] for t in targets} - run["items"].keys():
            raise ValueError(f"{name} lacks {len(absent)} targets")
        if (share := missing(run, targets)) > cfg["max_missing"] and run["kind"] == "judge":
            raise ValueError(f"{name}: {share:.1%} of answers are missing. Rerun the judge before analysing it.")
    scored = {}
    for name, run in runs.items():
        for reading in READINGS if run["kind"] != "claude" else ("vote",):
            scored[f"{name}|{reading}"] = outcomes(run, targets, reading)
    tables = {k: [passage_counts(p["targets"], v) for p in passages] for k, v in scored.items()}
    points = {k: estimates(add(rows)) for k, rows in tables.items()}
    draws = bootstrap(tables, cfg["bootstrap_draws"], cfg["bootstrap_seed"])
    orders = {name: order_effects(targets, run["items"]) for name, run in judges.items()}
    report = {
        "study": cfg["study"], "source": source, "passages": len(passages), "targets": len(targets),
        "bootstrap_draws": cfg["bootstrap_draws"],
        "methods": {k: {"estimates": points[k],
                        "interval_95": {m: interval([d[m] for d in draws[k]]) for m in points[k]},
                        "errors": taxonomy(targets, scored[k])} for k in scored},
        "order_effects": orders,
        "missing_answers": {name: missing(run, targets) for name, run in judges.items()},
        "judge_agreement_kappa": {
            f"{a} vs {b}": kappa(*([scored[f"{n}|vote"][t["id"]]["label"] for t in targets] for n in (a, b)))
            for a, b in combinations(judges, 2)},
    }
    baseline = cfg["comparison_baseline"]
    if source == "mams-test":
        # Unseen and authored passages are described, never tested: they were not part of the registered family.
        main = f"/{cfg['primary_prompt']}"
        local = [n for n, r in judges.items() if r["kind"] == "judge" and n.endswith(main)]
        paid = [n for n, r in judges.items() if r["kind"] == "claude" and n.endswith(main)]
        if len(local) != len(cfg["judges"]):
            raise ValueError("The primary analysis needs every registered local judge")
        report["primary"] = tests("local judges", local, points, draws, "graded", baseline, cfg["alpha"])
        report["use"] = {n: usable(n, "graded", points, draws, orders[n], baseline, cfg["use_criteria"]) for n in local}
        if paid:
            report["extension"] = tests("Claude judges", paid, points, draws, "vote", baseline, cfg["alpha"])
            report["use"].update({n: usable(n, "vote", points, draws, orders[n], baseline, cfg["use_criteria"])
                                  for n in paid})
    return report


def crossed(passages, runs):
    """Authored cards: exact contrasts per concept family. Four families are too few for an interval."""
    families = defaultdict(list)
    for entry in passages:
        families[entry["family"]].append(entry)
    report = {}
    for name, run in runs.items():
        reading = "vote" if run["kind"] == "claude" else "graded"
        scored = outcomes(run, [t for p in passages for t in p["targets"]], reading)
        fields = ("balanced_accuracy", "neutral_recall", "net_spillover", "net_misattribution")
        rows = {f: estimates(add(passage_counts(p["targets"], scored) for p in group)) for f, group in families.items()}
        rows["all"] = estimates(add(passage_counts(p["targets"], scored) for p in passages))
        report[name] = {f: {k: row[k] for k in fields} for f, row in rows.items()}
    return {"source": "authored", "cards": len(passages), "judges": report}


def show(report):
    for name, row in report["methods"].items():
        e = row["estimates"]
        print(f"{name:34s} concordance {e['concordance']:.3f}  balanced {e['balanced_accuracy']:.3f}  "
              f"neutral {e['neutral_recall']:.3f}  net spillover {e['net_spillover']:+.3f}")
    for family in ("primary", "extension"):
        for name, row in report.get(family, {}).get("tests", {}).items():
            low, high = row["interval_95"]
            print(f"{name}: {row['estimate']:+.3f} [{low:+.3f}, {high:+.3f}] Holm p = {row['p_holm']:.4f}")
    for name, row in report.get("use", {}).items():
        failed = [k for k, ok in row["checks"].items() if not ok]
        print(f"{name}: {'usable' if row['usable'] else 'not usable, fails ' + ', '.join(failed)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("mams-val", "mams-test", "unseen", "authored"), required=True)
    for name in ("data", "runs", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--ratings", type=Path, help="output of target_ratings summarise, needed for unseen passages")
    args = parser.parse_args()
    cfg = read_json(CONFIG)
    freeze = None if args.source == "mams-val" else check_freeze()
    passages, runs = load_passages(args.source, args.data), load_runs(args.runs, args.source)
    if args.source == "unseen":
        if not args.ratings:
            parser.error("unseen passages have no labels until people rate them: pass --ratings")
        passages = label_unseen(passages, read_json(args.ratings)["labels"])
    report = crossed(passages, runs) if args.source == "authored" else analyse(passages, runs, cfg, args.source)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, {"freeze_sha256": freeze, **report})
    if "methods" in report:
        show(report)


if __name__ == "__main__":
    main()
