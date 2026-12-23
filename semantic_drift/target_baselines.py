"""Baselines a language-model judge has to beat. Fitted on the MAMS training split only."""

import argparse
from collections import Counter
from importlib.metadata import version
from itertools import product
from pathlib import Path
import re

from .calibration_mams import CLASSES, read_split
from .contagion_run import digest, read_json, write_json
from .target_data import CONFIG, check_freeze, load_passages
from .target_metrics import add, estimates, graded, passage_counts

TOKEN = re.compile(r"\w+(?:'\w+)?|[^\w\s]")
BOUNDARY = re.compile(r"[.,;:!?()]|\b(?:but|and|while|although|though|however|yet|except|whereas|which)\b", re.I)
BASELINES = ("majority", "sentence_only", "target_only", "lexical_window", "supervised")


def tokens(text):
    return [token.lower() for token in TOKEN.findall(text)]


def views(text, start, end, window):
    """Token lists describing one target from its surroundings."""
    left, term, right = tokens(text[:start]), tokens(text[start:end]), tokens(text[end:])
    cuts = [match.end() for match in BOUNDARY.finditer(text, 0, start)]
    following = BOUNDARY.search(text, end)
    clause_start, clause_end = cuts[-1] if cuts else 0, following.start() if following else len(text)
    nearest = [f"L{i}_{w}" for i, w in enumerate(reversed(left[-3:]), 1)]
    nearest += [f"R{i}_{w}" for i, w in enumerate(right[:3], 1)]
    return {
        "sentence": left + term + right,
        "term": term,
        "window": ([f"T_{w}" for w in term] + [f"L_{w}" for w in left[-window:]]
                   + [f"R_{w}" for w in right[:window]]),
        "nearest": nearest,
        "clause": tokens(text[clause_start:start]) + ["<target>"] + tokens(text[end:clause_end]),
        "wide": left[-2 * window:] + ["<target>"] + right[:2 * window],
    }


def ngrams(items, longest):
    return [" ".join(items[i:i + n]) for n in range(1, longest + 1) for i in range(len(items) - n + 1)]


class View:
    """Pick one token list out of a row and expand it to n-grams."""

    def __init__(self, name, longest):
        self.name, self.longest = name, longest

    def __call__(self, row):
        return ngrams(row[self.name], self.longest)


def classifier(name, cfg):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline, make_union

    single = {"sentence_only": "sentence", "target_only": "term", "lexical_window": "window"}
    if name in single:
        # The registered controls: word unigrams and bigrams, L2 logistic regression, C = 1, no tuning.
        return make_pipeline(TfidfVectorizer(analyzer=View(single[name], 2)), LogisticRegression(C=1, max_iter=3000))
    parts = (("window", 2), ("nearest", 1), ("clause", 3), ("wide", 2), ("term", 2))
    features = make_union(*(TfidfVectorizer(analyzer=View(*part), sublinear_tf=True, min_df=2) for part in parts))
    return make_pipeline(features, LogisticRegression(max_iter=3000, **cfg["supervised"]))


def rows(sentences, window):
    return [views(s["text"], a["start"], a["end"], window) for s in sentences for a in s["aspects"]]


def fit_predict(name, cfg, train, passages):
    """Return class probabilities for each target id."""
    labels = [a["label"] for s in train for a in s["aspects"]]
    targets = [(p, t) for p in passages for t in p["targets"]]
    if name == "majority":
        counts = Counter(labels)
        return {t["id"]: {c: counts[c] / len(labels) for c in CLASSES} for _, t in targets}
    model = classifier(name, cfg)
    model.fit(rows(train, cfg["window"]), labels)
    scored = model.predict_proba([views(p["text"], t["start"], t["end"], cfg["window"]) for p, t in targets])
    return {t["id"]: dict(zip(model.classes_, map(float, row))) for (_, t), row in zip(targets, scored)}


def measure(passages, probabilities):
    outcomes = {key: graded([{"probabilities": value}]) for key, value in probabilities.items()}
    return estimates(add(passage_counts(p["targets"], outcomes) for p in passages))


def training(data):
    cfg = read_json(CONFIG)
    return cfg, read_split(data / "mams", "train", read_json(Path(cfg["benchmark_config"])))


def tune(data):
    """Choose the supervised settings, then the strongest baseline, by validation concordance."""
    cfg, train = training(data)
    passages = load_passages("mams-val", data)
    grid = []
    for values in product(*cfg["supervised_grid"].values()):
        setting = dict(zip(cfg["supervised_grid"], values))
        result = measure(passages, fit_predict("supervised", {**cfg, "supervised": setting}, train, passages))
        grid.append({**setting, **result})
        print(setting, {k: round(v, 4) for k, v in result.items()}, flush=True)
    best = max(grid, key=lambda row: row["concordance"])
    chosen = {key: best[key] for key in cfg["supervised_grid"]}
    if chosen != cfg["supervised"]:
        raise ValueError(f"The configuration pins {cfg['supervised']} but validation selects {chosen}")
    table = {name: measure(passages, fit_predict(name, cfg, train, passages)) for name in BASELINES}
    strongest = max(table, key=lambda name: table[name]["concordance"])
    if strongest != cfg["comparison_baseline"]:
        raise ValueError(f"The strongest validation baseline is {strongest}")
    return {"split": "mams-val", "passages": len(passages), "targets": sum(len(p["targets"]) for p in passages),
            "scikit_learn": version("scikit-learn"), "supervised_grid": grid, "selected": chosen,
            "comparison_baseline": strongest, "baselines": table}


def predict(data, source, out):
    if source != "mams-val":
        check_freeze()
    cfg, train = training(data)
    passages = load_passages(source, data)
    for name in BASELINES:
        items = {key: [{"probabilities": value}]
                 for key, value in fit_predict(name, cfg, train, passages).items()}
        write_json(out / f"{source}.{name}.json", {
            "method": name, "kind": "baseline", "source": source, "prompt": None,
            "config_sha256": digest(CONFIG), "scikit_learn": version("scikit-learn"), "items": items})
        print(f"{name}: {len(items)} targets", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    tuning = commands.add_parser("tune", help="reproduce the validation-only choices")
    scoring = commands.add_parser("predict", help="write baseline predictions for one split")
    scoring.add_argument("--source", choices=("mams-val", "mams-test", "unseen"), required=True)
    for command in (tuning, scoring):
        command.add_argument("--data", type=Path, required=True)
        command.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.command == "tune":
        write_json(args.out, tune(args.data))
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        predict(args.data, args.source, args.out)


if __name__ == "__main__":
    main()
