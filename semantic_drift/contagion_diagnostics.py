"""Post-hoc aggregate checks on logged passages, lexical properties and literal transfer."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from statistics import mean

from .contagion import allocate, lexical_context, target_pattern
from .contagion_run import digest, read_json, write_json

NORM_SHA256 = "78ac8107c78e116bb96538fae4faa47281a155f5f8fe39f30bbc6ea3db05b446"
FREQ_SHA256 = "cf2d527b964ab87da206c7e8922ee7bd336b7ee9d238fdec6479d3ec7642cac9"
MINILM = {
    "model.onnx": "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452",
    "tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
}


def summarize(data):
    return {"n": len(data), "mean": mean(data) if data else None}


def make(args):
    from historical.embeddings import MiniLM
    from historical.sources import plain_pickle
    from llama_cpp import Llama

    from .contagion import lexicon

    cfg = read_json(args.config)
    assignment = {a.key: a for a in allocate(cfg)}
    if digest(args.norms) != NORM_SHA256 or digest(args.frequency) != FREQ_SHA256:
        raise ValueError("Unexpected lexical reference files")
    if any(digest(args.encoder / name) != checksum for name, checksum in MINILM.items()):
        raise ValueError("Unexpected MiniLM revision")
    generator = cfg["models"]["generator"]
    model_path = args.models / generator["file"]
    if digest(model_path) != read_json(args.freeze)["models_sha256"]["generator"]:
        raise ValueError("Unexpected generator file")
    engine = Llama(model_path=str(model_path), vocab_only=True, verbose=False)
    norm = lexicon(args.norms)
    with args.frequency.open("rb") as file:
        freqs = plain_pickle(file)
    properties = {
        row["word"]: {
            "lexicality": row["lexicality"], "generator_subword_ids_count": len(
                engine.tokenize((" " + row["word"]).encode(), add_bos=False)
            ),
            "present_in_histwords_frequency_index": row["word"] in freqs,
            "histwords_2000_count_per_million": float(freqs[row["word"]].get(2000, 0) * 1e6)
            if row["word"] in freqs else None,
            "modern_norm_valence_centered": norm.get(row["word"]),
        }
        for row in cfg["stimuli"]
    }
    events = {}
    with args.events.open(encoding="utf-8") as file:
        for line in file:
            item = json.loads(line)
            events[item["key"]] = item.get("response", {}).get("text", "").strip()
    rows = read_json(args.scores)
    records = []
    terminal_generation = max(row["generation"] for row in rows)
    terminal_by_word_type = {
        lexicality: dict(Counter(row["status"] for row in rows
                                  if row["lexicality"] == lexicality and row["generation"] == terminal_generation))
        for lexicality in ("real", "nonce")
    }
    audit = {"clean_post_intervention_relay_inputs_examined": 0, "judge_or_probe_metadata_inputs": 0}
    with args.events.open(encoding="utf-8") as file:
        for line in file:
            event = json.loads(line)
            parts = event["key"].split("/")
            if len(parts) != 3 or parts[-1] != "relay" or int(parts[1]) < 2 or event["role"] != "generator":
                continue
            audit["clean_post_intervention_relay_inputs_examined"] += 1
            same_chain = [parts[0], str(int(parts[1]) - 1), "relay"]
            source = events["/".join(same_chain)]
            word = assignment[parts[0]].item["word"]
            expected = f"Target word: {word}\nPassage:\n{source}"
            if event["messages"][1]["content"] != expected:
                audit["judge_or_probe_metadata_inputs"] += 1
    for row in rows:
        if row["status"] != "ok":
            continue
        a = assignment[row["chain"]]
        seed = a.item["seed"].format(word=a.item["word"])
        key = f"{a.key}/{row['generation']}"
        passage = seed if row["generation"] == 0 else events[f"{key}/relay"]
        masked = target_pattern(a.item["word"]).sub("[MASK]", passage)
        definition_text = f"The object is {a.item['definition']}."
        alternate_text = f"The object is {a.item['alternative']}."
        records.append((row, masked, definition_text, alternate_text, "tray" in passage.casefold(),
                        bool(re.search(r"\blist\b", passage.casefold()))))
    model = MiniLM(args.encoder)
    phrases = sorted({text for _, p, d, a, *_ in records for text in (p, d, a)})
    compact = dict(zip(phrases, model.encode(phrases)))
    analysis = defaultdict(lambda: defaultdict(list))
    for row, phrase, original, alternative, tray, list_mentioned in records:
        label = f"{row['condition']}/{row['generation']}"
        vec = compact[phrase]
        analysis[label]["mask_definition_margin"].append(float(vec @ (compact[original] - compact[alternative])))
        analysis[label]["mentions_tray"].append(float(tray))
        analysis[label]["mentions_list"].append(float(list_mentioned))
    validation = read_json(args.validation_cases)
    lexical_validation = defaultdict(list)
    for case in validation:
        score = lexical_context(case["text"], case["word"], norm)["score"]
        if score is not None:
            lexical_validation[case["kind"]].append(score)
    return {"scope": "post-hoc diagnostics, conditional on observed passages", "prompt_audit": audit,
            "lexical_properties": properties, "terminal_chain_status_by_lexicality": terminal_by_word_type,
            "lexical_validation_by_planted_type": {key: summarize(values) for key, values in lexical_validation.items()},
            "per_condition_generation": {key: {k: summarize(v) for k, v in vals.items()}
                                         for key, vals in sorted(analysis.items())},
            "encoder_sha256": MINILM,
            "limitations": [
                "An embedding margin is similarity to two candidate descriptions, not evidence of denotational equivalence.",
                "Mention of a seed-fact word does not establish factual consistency.",
                "HistWords coverage and Warriner scores are descriptive properties, not contemporary frequency or polysemy controls.",
                "Prompt-boundary audit compares the transport input with the previous artifact, with content-level leakage screened separately.",
            ]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scores", "events", "models", "encoder", "frequency", "norms", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/contagion-pilot.json"))
    parser.add_argument("--freeze", type=Path, default=Path("configs/contagion-freeze.json"))
    parser.add_argument("--validation-cases", type=Path, default=Path("configs/contagion-validation.json"))
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, make(args))


if __name__ == "__main__":
    main()
