"""Score blinded calibration items with the original judges and balanced answer positions."""

import argparse
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path
import platform
from statistics import mean

from .calibration_mams import CONFIG, PILOT_CONFIG, ROLES, check_pilot, order_seeds
from .contagion import rating_question, stable_seed
from .contagion_run import Journal, digest, read_json, write_json
from .local_model import LocalModel


def item_scores(journal, role, model, card, seeds):
    definition = dict(zip(("definition", "alternative"), card["definitions"]))
    out = {}
    for instrument in ("affect", "denotation"):
        repeats = []
        for k, seed in enumerate(seeds):
            prompt, labels = rating_question(card["text"], card["word"], instrument, seed, definition)
            event = journal.execute(f"{card['id']}/{role}/{instrument}/{k}", role, prompt, {"options": labels},
                                    lambda: model.classify(prompt, labels))
            if event is not None:
                repeats.append(event["probabilities"])
        if len(repeats) == len(seeds):
            out[instrument] = {k: mean(p[k] for p in repeats) for k in sorted(repeats[0])}
    return out


def mechanisms(cards, predictions, role):
    """Exact contrasts on the finite crossed development panel, averaged over matched forms."""
    match, neutral, den, abstain = defaultdict(dict), [], [], []
    for card in cards:
        scores = predictions[card["id"]][role]
        if card["cell"] == "unresolved" and "denotation" in scores:
            abstain.append(max(scores["denotation"], key=scores["denotation"].get) == "unclear")
        if card["cell"] != "factorial":
            continue
        t, other, referent = card["intended_target"], card["distractor"], card["intended_referent"]
        match[card["word"]][t, other, referent] = scores
        if "affect" in scores and t == "neutral" and other != "neutral":
            neutral.append(max(scores["affect"], key=scores["affect"].get) == "neutral")
        if "denotation" in scores:
            den.append(max(scores["denotation"], key=scores["denotation"].get) == referent)
    results = defaultdict(list)
    for cells in match.values():
        def contrast(left, right, instrument):
            a, b = cells[left].get(instrument), cells[right].get(instrument)
            if a is None or b is None:
                return None
            if instrument == "denotation":
                return a["original"] - b["original"]
            return ((a["positive"] - a["negative"]) - (b["positive"] - b["negative"])) / 2

        for referent in ("original", "alternative"):
            for other in ("negative", "neutral", "positive"):
                results["target_polarity"].append(contrast(("positive", other, referent),
                                                           ("negative", other, referent), "affect"))
            results["unrelated_polarity_at_neutral_target"].append(contrast(("neutral", "positive", referent),
                                                                            ("neutral", "negative", referent), "affect"))
        for target in ("negative", "neutral", "positive"):
            for other in ("negative", "neutral", "positive"):
                results["definition_switch"].append(contrast((target, other, "original"),
                                                             (target, other, "alternative"), "denotation"))
    results.update(neutral_target_classification_in_emotional_context=neutral, definition_correct=den,
                   insufficient_referent_correct=abstain)
    return {k: {"n": len(ok), "estimate": mean(ok) if ok else None}
            for k, values in results.items() for ok in [[x for x in values if x is not None]]}


def run(args):
    cfg = read_json(CONFIG)
    freeze = check_pilot(cfg)
    pilot = read_json(PILOT_CONFIG)
    cards = sorted((c for c in read_json(args.key)["cards"].values() if c["split"] in args.split), key=lambda c:c["id"])
    if not cards or version("llama-cpp-python") != freeze["llama_cpp_python"]:
        raise ValueError("Empty panel or unexpected runtime")
    models = {r: args.models / pilot["models"][r]["file"] for r in ROLES}
    if any(digest(p) != freeze["models_sha256"][r] for r, p in models.items()):
        raise ValueError("Unexpected judge weights")
    stamp = {"source_sha256": digest(Path(__file__)), "panel_key_sha256": digest(args.key),
             "pilot_freeze_sha256": cfg["pilot_freeze_sha256"], "splits": sorted(set(args.split)),
             "models": {r: pilot["models"][r] for r in ROLES}, "model_sha256": {r: freeze["models_sha256"][r] for r in ROLES},
             "runtime": {"python": platform.python_version(), "llama_cpp_python": version("llama-cpp-python"), "threads": freeze["threads"]}}
    journal = Journal(args.out, stamp)
    scores = {c["id"]: {} for c in cards}
    for role in ROLES:
        model = LocalModel(models[role], pilot["models"][role], freeze["threads"])
        for i, card in enumerate(cards, 1):
            family = stable_seed(card["concept"], card["lexicality"])
            scores[card["id"]][role] = item_scores(journal, role, model, card, order_seeds(family, cfg["selection_seed"]))
            if i % 32 == 0:
                print(f"{role}: {i}/{len(cards)} cards", flush=True)
        del model
    write_json(args.out / "predictions.json", {"panel_key_sha256": digest(args.key), "scores":scores})
    development = [c for c in cards if c["split"] == "development"]
    summary = {"inference": stamp, "calls": journal.accounting(), "cards": len(cards)}
    if development:
        concepts = sorted({c["concept"] for c in development})
        summary["development_only"] = {
            role: {"pooled": mechanisms(development, scores, role),
                   "by_concept": {c: mechanisms([x for x in development if x["concept"] == c], scores, role)
                                  for c in concepts}} for role in ROLES}
    write_json(args.out / "aggregate.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("key", "models", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--split", nargs="+", choices=("development", "transport", "holdout"), required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
