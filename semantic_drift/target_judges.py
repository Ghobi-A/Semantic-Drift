"""Run the two free local judges. Interrupted runs resume from the journal without repeating calls."""

import argparse
from importlib.metadata import version
import os
from pathlib import Path
import platform
import time

from .calibration_mams import PILOT_CONFIG, PILOT_FREEZE, order_seeds
from .contagion import rating_question
from .contagion_run import Journal, digest, read_json, write_json
from .target_data import CONFIG, SOURCES, check_freeze, load_passages

PIVOT = "An emotional event unrelated to this word does not count."
DEFINITION = (" If the passage only mentions '{term}' and expresses no opinion of it, choose the option for no clear "
              "association, even when the passage praises or criticises something else.")


def question(text, term, prompt, seed):
    """The pilot's question word for word, or the same question with the rater guide's meaning of neutral."""
    messages, options = rating_question(text, term, "affect", seed)
    if prompt == "defined":
        before, pivot, after = messages[1]["content"].rpartition(PIVOT)
        if not pivot:
            raise ValueError("The pilot question changed")
        messages[1]["content"] = before + pivot + DEFINITION.format(term=term) + after
    elif prompt != "original":
        raise ValueError(f"Unknown prompt {prompt}")
    return messages, options


def requests(passages, prompt, order_seed):
    """Three rotations of the options for every target. Targets in one passage share the starting order."""
    for entry in passages:
        for order, seed in enumerate(order_seeds(entry["id"], order_seed)):
            for target in entry["targets"]:
                messages, options = question(entry["text"], target["term"], prompt, seed)
                yield target["id"], order, messages, options


def judge(model, name, passages, prompt, cfg, journal, progress=None):
    items = {t["id"]: [] for p in passages for t in p["targets"]}
    total = 3 * len(items)
    started = time.monotonic()
    for done, (identity, order, messages, options) in enumerate(requests(passages, prompt, cfg["order_seed"]), 1):
        answer = journal.execute(f"{identity}/{prompt}/{order}", name, messages, {"options": options},
                                 lambda: model.classify(messages, options))
        items[identity].append({"options": options, "probabilities": answer and answer["probabilities"]})
        if progress and (done % 100 == 0 or done == total):
            progress(f"{name} {prompt}: {done}/{total} calls, {time.monotonic() - started:.0f}s")
    return items


def run(args):
    from .local_model import LocalModel

    cfg, pilot, pins = read_json(CONFIG), read_json(PILOT_CONFIG), read_json(PILOT_FREEZE)
    freeze = None if args.source == "mams-val" else check_freeze()
    if args.limit and args.source != "mams-val":
        raise ValueError("Partial runs are only allowed on the validation split")
    if version("llama-cpp-python") != pins["llama_cpp_python"]:
        raise ValueError(f"Install llama-cpp-python {pins['llama_cpp_python']}")
    passages = load_passages(args.source, args.data)[:args.limit]
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.judge or cfg["judges"]:
        role = cfg["judges"][name]["pilot_role"]
        spec = pilot["models"][role]
        weights = args.data / "models" / spec["file"]
        if digest(weights) != pins["models_sha256"][role]:
            raise ValueError(f"Unexpected weights for {name}")
        stamp = {"study": cfg["study"], "freeze_sha256": freeze, "config_sha256": digest(CONFIG),
                 "source": args.source, "limit": args.limit, "judge": name, "model": spec,
                 "model_sha256": pins["models_sha256"][role],
                 "runtime": {"python": platform.python_version(), "machine": platform.machine(),
                             "llama_cpp_python": pins["llama_cpp_python"], "threads": args.threads}}
        journal = Journal(args.out / "journal" / f"{args.source}.{name}", stamp)
        model = LocalModel(weights, spec, args.threads)
        for prompt in args.prompt or cfg["prompts"]:
            items = judge(model, name, passages, prompt, cfg, journal, lambda line: print(line, flush=True))
            write_json(args.out / f"{args.source}.{name}.{prompt}.json", {
                "method": name, "kind": "judge", "source": args.source, "prompt": prompt, **stamp,
                "accounting": journal.accounting(), "items": items})
        del model


def main():
    cfg = read_json(CONFIG)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=SOURCES, required=True)
    parser.add_argument("--data", type=Path, required=True, help="directory written by target_data fetch")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--judge", nargs="+", choices=tuple(cfg["judges"]))
    parser.add_argument("--prompt", nargs="+", choices=tuple(cfg["prompts"]))
    parser.add_argument("--limit", type=int, help="first N passages, validation split only")
    parser.add_argument("--threads", type=int, default=min(5, os.cpu_count() or 1))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
