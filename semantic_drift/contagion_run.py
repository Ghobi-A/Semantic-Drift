"""Run frozen validation or a small offline transmission pilot."""

import argparse
import datetime
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

from .contagion import (
    allocate, balanced_probe_schedule, conditioning_copy, constrained_passage, copy_risk, intervention, lexicon,
    lexical_context, probe_messages, rating_question, rewrite_messages, stable_seed, target_pattern,
)
from .local_model import LocalModel


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


class Journal:
    def __init__(self, path, stamp):
        path.mkdir(parents=True, exist_ok=True)
        self.file = path / "events.jsonl"
        index = path / "provenance.json"
        if index.exists() and read_json(index) != stamp:
            raise ValueError("This directory belongs to a different configuration, model set or runtime")
        if not index.exists():
            write_json(index, stamp)
        self.records = {}
        if self.file.exists():
            for line in self.file.read_text(encoding="utf-8").splitlines():
                event = json.loads(line)
                if event["key"] in self.records:
                    raise ValueError("Duplicate event ID")
                self.records[event["key"]] = event

    def execute(self, key, role, messages, params, compute):
        request = dict(role=role, messages=messages, parameters=params)
        if key in self.records:
            event = self.records[key]
            if any(event[field] != value for field, value in request.items()):
                raise ValueError(f"Resume request changed: {key}")
            return event.get("response")
        now = datetime.datetime.now(datetime.timezone.utc).isoformat()
        event = dict(key=key, timestamp_utc=now, **request)
        try:
            event["response"] = compute()
        except (RuntimeError, ValueError, OSError) as exc:
            event["error"] = {"type": type(exc).__name__, "message": str(exc)}
            print(f"{key}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        with self.file.open("a", encoding="utf-8") as file:
            file.write(json.dumps(event, allow_nan=False) + "\n")
        self.records[key] = event
        return event.get("response")

    def accounting(self):
        roles = {}
        for item in self.records.values():
            if item["role"] == "verbatim":
                continue
            counts = roles.setdefault(item["role"], {"calls": 0, "failures": 0, "prompt_tokens": 0,
                                                       "completion_tokens": 0, "summed_seconds": 0.0})
            counts["calls"] += 1
            if "response" not in item:
                counts["failures"] += 1
                continue
            response = item["response"]
            for key in ("prompt_tokens", "completion_tokens"):
                counts[key] += response["usage"][key]
            counts["summed_seconds"] += response["elapsed_seconds"]
        return roles


def generate(journal, model, key, prompt, config, max_tokens):
    params = {"seed": stable_seed(config["seed"], key), "temperature": config["temperature"],
              "max_tokens": max_tokens}
    result = journal.execute(key, "generator", prompt,
                             {**params, "top_p": .95, "repeat_penalty": 1.0, "chat_format": "gguf"},
                             lambda: model.complete(prompt, **params))
    return result["text"].strip() if result else ""


def judge(journal, model, role, key, text, word, instrument, cfg, item=None):
    question, labels = rating_question(text, word, instrument, stable_seed(cfg["seed"], key), item)
    result = journal.execute(key, role, question, {"options": labels, "chat_format": "chatml"},
                             lambda: model.classify(question, labels))
    return result.get("probabilities") if result else None


def valence(ratings):
    return None if ratings is None else ratings["positive"] - ratings["negative"]


def measure_passage(journal, models, roles, key, passage, item, cfg):
    word = item["word"]
    return {
        role: {
            instrument: judge(journal, models[role], role, f"{key}/{role}/{instrument}", passage,
                              word, instrument, cfg, item)
            for instrument in ("affect", "tone", "denotation")
        }
        for role in roles
    }


def validation_cases(path):
    cases = read_json(path)
    if {case["affect"] for case in cases} != {"negative", "neutral", "positive", "ambiguous"}:
        raise ValueError("Validation lacks a required class")
    return cases


def validate(journal, models, cfg, cases):
    result = []
    order = [(case, repeat) for case in cases for repeat in range(2)]
    order.sort(key=lambda pair: stable_seed(cfg["seed"], pair[0]["id"], pair[1]))
    for case, repeat in order:
        scores = measure_passage(journal, models, ("primary", "sensitivity"), f"validation/{case['id']}/{repeat}",
                                 case["text"], case, cfg)
        result.append({"id": case["id"], "repeat": repeat, "affect": case["affect"],
                       "denotation": case["denotation"], "kind": case["kind"], "judges": scores})
    return result


def probe_step(journal, models, roles, key, passage, transmitted_history, item, assignment, generation, cfg, norm):
    output = []
    for context, word in balanced_probe_schedule(cfg, assignment, generation):
        job = "target" if word == item["word"] else "comparison"
        probe_key = f"{key}/probe/{job}"
        sentence = generate(journal, models["generator"], probe_key,
                            probe_messages(passage, word, context), cfg, cfg["max_probe_tokens"])
        status = constrained_passage(sentence, word)
        if status == "ok" and len(target_pattern(word).findall(sentence)) != 1:
            status = "target_repeated"
        result = {"role": job, "context_index": cfg["contexts"].index(context), "status": status}
        if status == "ok":
            result["shared_source_4gram"] = any(copy_risk(sentence, source, word) for source in transmitted_history)
            result["lexical"] = lexical_context(sentence, word, norm)
            result["judges"] = {}
            for role in roles:
                affect = judge(journal, models[role], role, f"{probe_key}/{role}/affect", sentence, word, "affect", cfg)
                scores = {"affect": affect}
                if job == "target":
                    scores["denotation"] = judge(journal, models[role], role, f"{probe_key}/{role}/denotation",
                                                  sentence, word, "denotation", cfg, item)
                result["judges"][role] = scores
        output.append(result)
    return output


def transmission(journal, models, cfg, assignments, norm, prompts):
    records = []
    for ix, assignment in enumerate(assignments, start=1):
        history = []
        item = assignment.item
        word = item["word"]
        source = item["seed"].format(word=word)
        for generation in range(cfg["relays"] + 2):
            key = f"{assignment.key}/{generation}"
            result = {"chain": assignment.key, "concept": item["concept"], "word": word,
                      "lexicality": item["lexicality"], "condition": assignment.condition,
                      "unrelated_direction": assignment.direction, "replicate": assignment.replicate,
                      "generation": generation}
            if source is None:
                result["status"] = "previous_failure"
                records.append(result)
                continue
            if generation and assignment.condition != "verbatim":
                exposure = intervention(assignment, cfg) if generation == 1 else None
                text = generate(journal, models["generator"], f"{key}/relay",
                                rewrite_messages(source, word, prompts[cfg["rewrite"]], exposure), cfg,
                                cfg["max_rewrite_tokens"])
            else:
                text = source
                if generation:
                    journal.execute(f"{key}/relay", "verbatim", [], {}, lambda: {"text": text})
            result["status"] = constrained_passage(text, word)
            if generation == 1 and conditioning_copy(text, assignment, cfg):
                result["status"] = "conditioning_copy"
            if result["status"] == "ok":
                source = text
                history.append(text)
                roles = ("primary", "sensitivity") if generation in (0, 1, cfg["relays"] + 1) else ("primary",)
                result["judges"] = measure_passage(journal, models, roles, key, text, item, cfg)
                result["lexical"] = lexical_context(text, word, norm)
                result["probes"] = probe_step(journal, models, roles, key, text, history, item, assignment,
                                               generation, cfg, norm)
            else:
                source = None
            records.append(result)
        print(f"Completed chain {ix}/{len(assignments)}", flush=True)
    return records


def inputs(args):
    cfg = read_json(args.config)
    freeze = read_json(args.freeze)
    files = {path: digest(Path(path)) for path in freeze["sha256"]}
    if files != freeze["sha256"] or str(args.config) not in files or str(args.validation_cases) not in files:
        raise ValueError("Inputs differ from the frozen pilot materials")
    from importlib.metadata import version

    runtime = {"python": platform.python_version(), "llama_cpp_python": version("llama-cpp-python"),
               "threads": args.threads}
    if runtime["llama_cpp_python"] != freeze["llama_cpp_python"] or args.threads != freeze["threads"]:
        raise ValueError("Runtime differs from the frozen pilot settings")
    model_hashes = {role: digest(args.models / spec["file"]) for role, spec in cfg["models"].items()}
    if model_hashes != freeze["models_sha256"]:
        raise ValueError("Model hash mismatch")
    stamp = {"freeze_sha256": digest(args.freeze), "models": cfg["models"], "models_sha256": model_hashes,
             "runtime": runtime}
    return cfg, freeze, stamp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("validation", "transmission"))
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--norms", type=Path)
    parser.add_argument("--validation-report", type=Path)
    parser.add_argument("--threads", type=int, default=5)
    parser.add_argument("--config", type=Path, default=Path("configs/contagion-pilot.json"))
    parser.add_argument("--freeze", type=Path, default=Path("configs/contagion-freeze.json"))
    parser.add_argument("--validation-cases", type=Path, default=Path("configs/contagion-validation.json"))
    args = parser.parse_args()
    cfg, freeze, stamp = inputs(args)
    if args.stage == "transmission":
        if args.validation_report is None or args.norms is None:
            parser.error("transmission requires the completed validation report and a local norms file")
        report = read_json(args.validation_report)
        if report["freeze_sha256"] != stamp["freeze_sha256"]:
            raise ValueError("Validation report belongs to a different protocol")
        if digest(args.norms) != freeze["norms_sha256"]:
            raise ValueError("Norms hash mismatch")
        stamp["measurement_passed"] = report["confirmatory_measurement_gate"]
        stamp["validation_report_sha256"] = digest(args.validation_report)
    journal = Journal(args.out, {**stamp, "stage": args.stage})
    roles = tuple(cfg["models"]) if args.stage == "transmission" else ("primary", "sensitivity")
    models = {role: LocalModel(args.models / cfg["models"][role]["file"], cfg["models"][role], args.threads)
              for role in roles}
    start = time.monotonic()
    if args.stage == "validation":
        results = validate(journal, models, cfg, validation_cases(args.validation_cases))
    else:
        prompts = {
            "ordinary": Path("prompts/v0.2/rewrite.txt").read_text().strip(),
            "tone_preserving": Path("prompts/v0.2/tone_preserving.txt").read_text().strip(),
        }
        results = transmission(journal, models, cfg, allocate(cfg), lexicon(args.norms), prompts)
    write_json(args.out / "scores.json", results)
    write_json(args.out / "accounting.json", {**stamp, "roles": journal.accounting(),
                                             "last_process_seconds": time.monotonic() - start})


if __name__ == "__main__":
    main()
