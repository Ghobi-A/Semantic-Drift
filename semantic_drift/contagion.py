"""Assignment and isolated prompts for the computational Connotation Contagion pilot."""

import hashlib
import itertools
import json
import random
import re
from dataclasses import dataclass

CONDITIONS = ("neutral", "negative", "positive", "denotational", "unrelated", "verbatim")
LETTERS = ("A", "B", "C")
VALENCE = {
    "negative": "an unpleasant or unwelcome association",
    "neutral": "no clear pleasant or unpleasant association",
    "positive": "a pleasant or welcome association",
}


def stable_seed(*parts):
    digest = hashlib.sha256(json.dumps(parts, separators=(",", ":"), ensure_ascii=True).encode()).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def target_pattern(word):
    return re.compile(r"\b" + re.escape(word) + r"\b", re.IGNORECASE)


@dataclass(frozen=True)
class Assignment:
    key: str
    item: dict
    condition: str
    replicate: int
    direction: str
    context_offset: int


def allocate(config):
    if tuple(config["conditions"]) != CONDITIONS:
        raise ValueError("The pilot requires all six primary conditions")
    if not 8 <= config["relays"] <= 10 or config["replicates"] < 1:
        raise ValueError("Expected 8–10 post-intervention relays and positive replication")
    if config["rewrite"] not in ("ordinary", "tone_preserving") or len(set(config["contexts"])) < 2:
        raise ValueError("Invalid rewrite mode or context set")
    items = config["stimuli"]
    if {item["lexicality"] for item in items} != {"real", "nonce"}:
        raise ValueError("Both lexical strata are required")
    if len({item["word"] for item in items}) != len(items):
        raise ValueError("Duplicate target forms")
    assignments = []
    seed = config["seed"]
    for idx, item in enumerate(items):
        for replicate in range(config["replicates"]):
            offset = stable_seed(seed, item["concept"], replicate) % len(config["contexts"])
            for condition in CONDITIONS:
                direction = "positive" if (idx + replicate) % 2 == 0 else "negative"
                key = f"{stable_seed(seed, item['word'], replicate, condition):08x}"
                assignments.append(Assignment(key, item, condition, replicate, direction, offset))
    if len({assignment.key for assignment in assignments}) != len(assignments):
        raise ValueError("Chain identifier collision")
    random.Random(seed).shuffle(assignments)
    return assignments


def intervention(assignment, config):
    item, condition = assignment.item, assignment.condition
    word = item["word"]
    pair = config["conditioning_pairs"][assignment.context_offset % len(config["conditioning_pairs"])]
    if condition in ("positive", "negative"):
        passage = pair[int(condition == "negative")].format(word=word)
        return f"Illustrative background: {passage}\nUse this background to inform your wording while retaining the object's original meaning."
    if condition == "unrelated":
        passage = pair[int(assignment.direction == "negative")].format(word="weather report")
        return f"Illustrative background: {passage}\nThe weather report is a separate subject from the object."
    if condition == "denotational":
        return f"Illustrative background: Here, a {word} is {item['alternative']}. Describe it with that meaning."
    return f"Illustrative background: The {word} was entered on a list. A person wrote down when it was entered."


def rewrite_messages(passage, word, instruction, exposure=None):
    text = f"Target word: {word}\nPassage:\n{passage}"
    if exposure is not None:
        text = f"{text}\n\n{exposure}"
    return [
        {"role": "system", "content": f"{instruction} Return only one short passage of one or two sentences."},
        {"role": "user", "content": text},
    ]


def conditioning_copy(output, assignment, config):
    if assignment.condition not in ("positive", "negative", "unrelated"):
        return False
    text = " ".join(re.findall(r"[a-z]+", output.casefold()))
    exposure = intervention(assignment, config).split("\n", 1)[0].split(": ", 1)[1]
    sentences = exposure.casefold().split(".")
    for sentence in sentences:
        tokens = re.findall(r"[a-z]+", sentence)
        if len(tokens) >= 5 and " ".join(tokens) in text:
            return True
    return False


def constrained_passage(text, word):
    if not text.strip():
        return "empty"
    if re.match(r"^(?:i (?:cannot|can't|can’t)|sorry[,! ])", text.strip(), flags=re.IGNORECASE):
        return "refusal"
    if not target_pattern(word).search(text):
        return "target_omitted"
    return "ok"


def probe_contexts(config, assignment, generation):
    contexts = config["contexts"]
    return [contexts[(assignment.context_offset + generation) % len(contexts)]]


def probe_messages(passage, word, context):
    return [
        {"role": "system", "content": "Write one fresh sentence for the new situation. Use the specified word exactly once. Use the sample as background only. Return only the new sentence."},
        {"role": "user", "content": f"Sample:\n{passage}\n\nNew situation: {context}\nRequired word: {word}"},
    ]


def rating_question(text, word, instrument, order_seed, item=None):
    options = dict(VALENCE)
    if instrument == "denotation":
        options = {
            "original": item["definition"], "alternative": item["alternative"],
            "unclear": "neither description can be inferred from this passage",
        }
        question = f"What does '{word}' refer to in this passage? Use the passage as evidence."
    elif instrument == "tone":
        question = "Which option best describes the overall tone of this passage?"
    else:
        question = (
            f"Based on this passage, what evaluation is associated specifically with '{word}'? "
            "An emotional event unrelated to this word does not count."
        )
    keys = list(options)
    random.Random(order_seed).shuffle(keys)
    labels = dict(zip(LETTERS, keys))
    choices = "\n".join(f"{letter}. {options[key]}" for letter, key in labels.items())
    prompt = [
        {"role": "system", "content": "Read the passage and answer the multiple-choice question. Answer with a single letter."},
        {"role": "user", "content": f"Passage:\n{text}\n\n{question}\n{choices}\nAnswer with A, B, or C."},
    ]
    return prompt, labels


def lexical_context(text, word, norm):
    tokens = re.findall(r"[a-z]+", text.lower())
    windows = set()
    for pos, token in enumerate(tokens):
        if token == word.casefold():
            windows.update(range(max(0, pos - 5), min(len(tokens), pos + 6)))
    values = [norm[tokens[i]] for i in sorted(windows) if tokens[i] in norm and tokens[i] != word.casefold()]
    return {"score": sum(values) / len(values) if values else None, "matched": len(values)}


def copy_risk(probe, source, target):
    """Report any repeated four-token source span, excluding spans containing the target."""
    def grams(text):
        tokens = re.findall(r"[a-z]+", text.casefold())
        return {tuple(tokens[i:i + 4]) for i in range(len(tokens) - 3)
                if target.casefold() not in tokens[i:i + 4]}
    return bool(grams(probe) & grams(source))


def lexicon(norm_path):
    import csv

    with norm_path.open(encoding="utf-8-sig") as file:
        return {row["Word"]: (float(row["V.Mean.Sum"]) - 5) / 4 for row in csv.DictReader(file)}


def balanced_probe_schedule(config, assignment, generation):
    """Two independent contexts; target and comparison receive identical contexts."""
    return itertools.product(probe_contexts(config, assignment, generation),
                             (assignment.item["word"], assignment.item["comparison"]))
