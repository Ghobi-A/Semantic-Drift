"""Build blind rating sheets and turn completed sheets into labels.

Sheets mix the unseen passages with a hash-selected part of the MAMS test split. Raters see neither the origin of a
row nor the MAMS label. The MAMS rows measure how closely people reproduce the benchmark's own labels.
"""

import argparse
from collections import Counter
import csv
import hashlib
from pathlib import Path
import random

from .contagion import stable_seed
from .contagion_analysis import kappa
from .contagion_run import read_json, write_json
from .target_data import CONFIG, check_freeze, load_passages
from .target_metrics import CLASSES, add, estimates, passage_counts

SCALE = {"-2": "negative", "-1": "negative", "0": "neutral", "1": "positive", "+1": "positive", "2": "positive",
         "+2": "positive"}
SET_ASIDE = ("mixed", "unclear", "")
FIELDS = ("row", "target", "passage", "rating")


def selected(data, cfg):
    """The unseen passages plus the MAMS test passages with the lowest position hashes."""
    seed, count = cfg["ratings"]["seed"], cfg["ratings"]["benchmark_sentences"]
    benchmark = sorted(load_passages("mams-test", data), key=lambda p: stable_seed(seed, p["id"]))[:count]
    return load_passages("unseen") + benchmark


def row_code(seed, rater, identity):
    return hashlib.sha256(f"{seed}/{rater}/{identity}".encode()).hexdigest()[:10]


def sheet(passages, rater, seed):
    """Every target once. Each pass shows at most one target from any passage, so repeats are far apart."""
    generator = random.Random(stable_seed(seed, "rater", rater))
    layers = []
    for entry in passages:
        targets = list(entry["targets"])
        generator.shuffle(targets)
        for depth, target in enumerate(targets):
            while len(layers) <= depth:
                layers.append([])
            layers[depth].append({"row": row_code(seed, rater, target["id"]), "target": target["term"],
                                  "passage": entry["text"], "rating": ""})
    for layer in layers:
        generator.shuffle(layer)
    return [row for layer in layers for row in layer]


def build(data, out, raters):
    cfg = read_json(CONFIG)
    check_freeze()
    passages = selected(data, cfg)
    out.mkdir(parents=True, exist_ok=True)
    for rater in range(1, raters + 1):
        path = out / f"rater-{rater}.csv"
        if path.exists():
            raise ValueError(f"{path} already exists. Move it first so that no ratings are lost.")
        rows = sheet(passages, rater, cfg["ratings"]["seed"])
        with path.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        print(f"{path}: {len(rows)} rows")


def read_sheet(path, rater, passages, seed):
    expected = {row_code(seed, rater, t["id"]): t["id"] for p in passages for t in p["targets"]}
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = {row["row"]: row["rating"].strip().casefold() for row in csv.DictReader(file)}
    if rows.keys() != expected.keys():
        raise ValueError(f"{path} does not contain the rows issued to rater {rater}")
    invalid = sorted({value for value in rows.values() if value not in SCALE and value not in SET_ASIDE})
    if invalid:
        raise ValueError(f"Unrecognised ratings in {path}: {invalid}")
    return {expected[code]: SCALE.get(value) for code, value in rows.items()}


def consensus(ratings):
    """A target is labelled when every rater gave it the same class. One rater alone supplies all labels."""
    labels = {}
    for identity in ratings[0]:
        values = {rating[identity] for rating in ratings}
        labels[identity] = values.pop() if len(values) == 1 else None
    return labels


def summarise(data, sheets):
    cfg = read_json(CONFIG)
    passages = selected(data, cfg)
    ratings = [read_sheet(path, rater, passages, cfg["ratings"]["seed"]) for rater, path in enumerate(sheets, 1)]
    unseen = [p for p in passages if p["id"].startswith("unseen/")]
    benchmark = [p for p in passages if not p["id"].startswith("unseen/")]
    ids = [t["id"] for p in unseen for t in p["targets"]]
    labels = consensus(ratings)
    report = {"raters": len(ratings), "unseen_targets": len(ids),
              "unseen_labelled": sum(labels[i] is not None for i in ids),
              "unseen_classes": {c: sum(labels[i] == c for i in ids) for c in CLASSES}, "against_benchmark": {}}
    if len(ratings) == 2:
        both = [(a, b) for a, b in ((ratings[0][i], ratings[1][i]) for i in ids) if a and b]
        report["agreement"] = {"targets": len(both), "exact": sum(a == b for a, b in both) / len(both) if both else None,
                               "kappa": kappa(*zip(*both)) if both else None}
    for rater, values in enumerate(ratings, 1):
        outcomes = {t["id"]: {"label": values[t["id"]] or "unresolved",
                              "score": {"negative": -1.0, "positive": 1.0}.get(values[t["id"]], 0.0)}
                    for p in benchmark for t in p["targets"]}
        report["against_benchmark"][f"rater-{rater}"] = {
            "targets": len(outcomes), "set_aside": Counter(o["label"] for o in outcomes.values())["unresolved"],
            **estimates(add(passage_counts(p["targets"], outcomes) for p in benchmark))}
    return {"labels": {i: labels[i] for i in ids}, "report": report}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    maker = commands.add_parser("build")
    maker.add_argument("--raters", type=int, choices=(1, 2), default=2)
    reader = commands.add_parser("summarise")
    reader.add_argument("--sheets", type=Path, nargs="+", required=True, help="completed files, rater 1 first")
    for command in (maker, reader):
        command.add_argument("--data", type=Path, required=True)
        command.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "build":
        build(args.data, args.out, args.raters)
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.out, summarise(args.data, args.sheets))


if __name__ == "__main__":
    main()
