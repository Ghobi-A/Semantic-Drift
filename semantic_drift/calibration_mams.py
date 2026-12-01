"""Run the original target-affect judges against privately held MAMS review text."""

import argparse
import itertools
import platform
from importlib.metadata import version
from pathlib import Path
from xml.etree import ElementTree

from .contagion import rating_question, stable_seed
from .contagion_run import Journal, digest, read_json, write_json
from .local_model import LocalModel

CONFIG = Path("configs/target-calibration.json")
PILOT_FREEZE = Path("configs/contagion-freeze.json")
PILOT_CONFIG = Path("configs/contagion-pilot.json")
CLASSES = ("negative", "neutral", "positive")
ROLES = ("primary", "sensitivity")


def read_split(directory, split, config):
    path = directory / (split + ".xml")
    if digest(path) != config["mams_atsa_xml_sha256"][split]:
        raise ValueError(f"Unexpected {split} XML checksum")
    sentences = []
    for index, sentence in enumerate(ElementTree.parse(path).findall("./sentence")):
        text = sentence.findtext("text")
        aspects = []
        for node in sentence.findall("./aspectTerms/aspectTerm"):
            term, label = node.get("term"), node.get("polarity")
            start, end = int(node.get("from")), int(node.get("to"))
            if label not in CLASSES or text[start:end] != term or not (0 <= start < end <= len(text)):
                raise ValueError(f"Invalid span or class in {split} sentence {index}")
            aspects.append(dict(term=term, label=label, start=start, end=end))
        if len({a["label"] for a in aspects}) < 2:
            raise ValueError(f"Expected distinct polarities in {split} sentence {index}")
        sentences.append(dict(index=index, text=text, aspects=aspects))
    return sentences


def selected_indices(sentences, cfg):
    indices = [s["index"] for s in sentences]
    return sorted(sorted(indices, key=lambda i: (stable_seed(cfg["selection_seed"], "mams", i), i))
                  [:cfg["judge_sentences"]])


def order_seeds(index, seed):
    # Use the pilot question verbatim. Find a seed for each cyclic permutation.
    _, first = rating_question("", "", "affect", stable_seed(seed, index, "order"))
    base = tuple(first.values())
    wanted = [base[i:] + base[:i] for i in range(len(base))]
    seeds = {}
    for candidate in itertools.count():
        _, labels = rating_question("", "", "affect", candidate)
        order = tuple(labels.values())
        if order in wanted:
            seeds.setdefault(order, candidate)
        if len(seeds) == len(wanted):
            return [seeds[order] for order in wanted]


def check_pilot(cfg):
    freeze = read_json(PILOT_FREEZE)
    if digest(PILOT_FREEZE) != cfg["pilot_freeze_sha256"]:
        raise ValueError("Unexpected pilot freeze")
    for file in (PILOT_CONFIG, Path("semantic_drift/local_model.py"), Path("semantic_drift/contagion.py"),
                 Path("semantic_drift/contagion_run.py")):
        if digest(file) != freeze["sha256"][str(file)]:
            raise ValueError(f"Pilot source changed: {file}")
    return freeze


def run(args):
    cfg = read_json(CONFIG)
    freeze = check_pilot(cfg)
    pilot = read_json(PILOT_CONFIG)
    sentences = read_split(args.xml, "test", cfg)
    selected = selected_indices(sentences, cfg)
    if version("llama-cpp-python") != freeze["llama_cpp_python"]:
        raise ValueError("Unexpected llama-cpp-python version")
    for role in ROLES:
        artifact = args.models / pilot["models"][role]["file"]
        if digest(artifact) != freeze["models_sha256"][role]:
            raise ValueError(f"Unexpected checkpoint for {role}")
    stamp = dict(config_sha256=digest(CONFIG), runner_sha256=digest(Path(__file__)),
                 dataset_revision=cfg["mams_revision"], roles=list(ROLES),
                 models={role: pilot["models"][role] for role in ROLES},
                 model_sha256={role: freeze["models_sha256"][role] for role in ROLES},
                 runtime=dict(python=platform.python_version(), llama_cpp_python=version("llama-cpp-python"),
                              threads=freeze["threads"]))
    journal = Journal(args.out, stamp)
    for role in ROLES:
        spec = pilot["models"][role]
        model = LocalModel(args.models / spec["file"], spec, freeze["threads"])
        for position, i in enumerate(selected, 1):
            row = sentences[i]
            for order, seed in enumerate(order_seeds(i, cfg["selection_seed"])):
                for j, aspect in enumerate(row["aspects"]):
                    question, labels = rating_question(row["text"], aspect["term"], "affect", seed)
                    journal.execute(f"{i}/{j}/{role}/{order}", role, question, {"options": labels},
                                    lambda: model.classify(question, labels))
            if position % 16 == 0:
                print(f"{role}: {position}/{len(selected)} sentences", flush=True)
        del model
    write_json(args.out / "accounting.json", {**stamp, "calls": journal.accounting()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("xml", "models", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
