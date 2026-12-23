"""Outcome measures for target attribution. Standard library only.

Every measure is a ratio of sums over passages, so whole passages can be resampled without recomputing anything
from individual targets.
"""

from collections import Counter
from itertools import combinations
import random
from statistics import mean

CLASSES = ("negative", "neutral", "positive")
ORDINAL = {"negative": -1.0, "neutral": 0.0, "positive": 1.0, "unresolved": 0.0}
OPPOSITE = {"negative": "positive", "positive": "negative"}
ERRORS = ("spillover", "misattribution", "inversion", "neutral_overread", "neutral_missed", "unresolved")
TOLERANCE = 1e-12


def argmax(probabilities):
    return max(CLASSES, key=lambda label: probabilities[label])


def graded(responses):
    """Average the class probabilities over option orders. Any missing order makes the target unresolved."""
    if not responses or any(r.get("probabilities") is None for r in responses):
        return {"label": "unresolved", "score": 0.0}
    average = {label: mean(r["probabilities"][label] for r in responses) for label in CLASSES}
    return {"label": argmax(average), "score": average["positive"] - average["negative"]}


def chosen(response):
    """The single label selected in one option order."""
    if response.get("probabilities") is not None:
        return argmax(response["probabilities"])
    return response.get("label")


def vote(responses):
    """Majority label over option orders, for judges that only return a letter."""
    labels = [chosen(r) for r in responses]
    if not labels or None in labels:
        return {"label": "unresolved", "score": 0.0}
    label, count = Counter(labels).most_common(1)[0]
    return {"label": label if 2 * count > len(labels) else "unresolved",
            "score": mean(ORDINAL[value] for value in labels)}


READINGS = {"graded": graded, "vote": vote}


def error_type(gold, predicted, neighbours):
    """Name one error. The categories are exclusive and cover every wrong answer.

    A label that matches a neighbour is consistent with that neighbour being the cause. It does not show it.
    The net measures below subtract how often the same mistake happens without a matching neighbour.
    """
    if predicted == gold:
        return "correct"
    if predicted == "unresolved":
        return "unresolved"
    if gold == "neutral":
        return "spillover" if predicted in neighbours else "neutral_overread"
    if predicted == "neutral":
        return "neutral_missed"
    return "misattribution" if predicted in neighbours else "inversion"


def passage_counts(targets, outcomes):
    """Additive counts for one passage. `outcomes` maps target ids to a label and a score."""
    row = Counter()
    rows = [(t["label"], outcomes[t["id"]], t["neighbours"]) for t in targets]
    pairs, joint = [], []
    for (gold_a, a, _), (gold_b, b, _) in combinations(rows, 2):
        if gold_a == gold_b:
            continue
        gap = (a["score"] - b["score"]) * (1 if ORDINAL[gold_a] > ORDINAL[gold_b] else -1)
        pairs.append(0.5 if abs(gap) <= TOLERANCE else float(gap > 0))
        joint.append(float(a["label"] == gold_a and b["label"] == gold_b))
    if pairs:
        row["passages"] += 1
        row["concordant"] += mean(pairs)
        row["joint"] += mean(joint)
    for gold, outcome, neighbours in rows:
        label = outcome["label"]
        row["n", gold] += 1
        row["hit", gold] += label == gold
        row["error", error_type(gold, label, neighbours)] += 1
        polar = {n for n in neighbours if n in OPPOSITE}
        if gold == "neutral" and len(polar) == 1:
            side = polar.pop()
            row["beside", side] += 1
            row["toward", side] += label == side
            row["against", side] += label == OPPOSITE[side]
        elif gold in OPPOSITE:
            present = OPPOSITE[gold] in neighbours
            row["polar", present] += 1
            row["flipped", present] += label == OPPOSITE[gold]
    return row


def ratio(top, bottom):
    return top / bottom if bottom else None


def combine(function, *values):
    return None if any(v is None for v in values) else function(*values)


def estimates(total):
    recall = {label: ratio(total["hit", label], total["n", label]) for label in CLASSES}
    pull = {side: combine(lambda a, b: a - b, ratio(total["toward", side], total["beside", side]),
                          ratio(total["against", side], total["beside", side])) for side in OPPOSITE}
    return {
        "concordance": ratio(total["concordant"], total["passages"]),
        "joint_pair_accuracy": ratio(total["joint"], total["passages"]),
        "balanced_accuracy": combine(lambda *r: mean(r), *recall.values()),
        "direction_accuracy": combine(lambda a, b: (a + b) / 2, recall["negative"], recall["positive"]),
        "neutral_recall": recall["neutral"],
        # Averaging the two sides cancels a judge's general lean toward one polarity.
        "net_spillover": combine(lambda a, b: (a + b) / 2, pull["negative"], pull["positive"]),
        "net_misattribution": combine(lambda a, b: a - b, ratio(total["flipped", True], total["polar", True]),
                                      ratio(total["flipped", False], total["polar", False])),
    }


def add(rows):
    total = Counter()
    for row in rows:
        for key, value in row.items():
            total[key] += value
    return total


def bootstrap(tables, draws, seed):
    """Resample whole passages. Every method sees the same resampled passages, so contrasts stay paired."""
    size = {len(rows) for rows in tables.values()}
    if len(size) != 1:
        raise ValueError("Methods must be scored on the same passages")
    n = size.pop()
    keys = sorted({key for rows in tables.values() for row in rows for key in row}, key=str)
    columns = {name: {key: [row[key] for row in rows] for key in keys} for name, rows in tables.items()}
    generator = random.Random(seed)
    results = {name: [] for name in tables}
    for _ in range(draws):
        picked = generator.choices(range(n), k=n)
        for name, table in columns.items():
            total = Counter({key: sum(map(column.__getitem__, picked)) for key, column in table.items()})
            results[name].append(estimates(total))
    return results


def percentile(values, q):
    ordered = sorted(values)
    position = q * (len(ordered) - 1)
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def interval(values, level=0.95):
    tail = (1 - level) / 2
    kept = [v for v in values if v is not None]
    return [percentile(kept, tail), percentile(kept, 1 - tail)] if kept else None


def p_value(values):
    """Two-sided bootstrap p-value against zero."""
    low, high = sum(v <= 0 for v in values), sum(v >= 0 for v in values)
    return min(1.0, 2 * (min(low, high) + 1) / (len(values) + 1))


def holm(p_values):
    """Holm step-down adjustment. Returns adjusted p-values under the same names."""
    adjusted, running = {}, 0.0
    for rank, name in enumerate(sorted(p_values, key=p_values.get)):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[name]))
        adjusted[name] = running
    return adjusted


def taxonomy(targets, outcomes):
    counts = Counter(error_type(t["label"], outcomes[t["id"]]["label"], t["neighbours"]) for t in targets)
    wrong = sum(counts[name] for name in ERRORS)
    return {"targets": len(targets), "wrong": wrong,
            "counts": {name: counts[name] for name in ERRORS},
            "share_of_errors": {name: ratio(counts[name], wrong) for name in ERRORS}}


def order_effects(targets, responses):
    """Sensitivity to where an option sits, kept apart from how accurate the averaged answer is."""
    same, positions, by_position, complete = [], Counter(), {}, 0
    for target in targets:
        answers = responses[target["id"]]
        labels = [chosen(r) for r in answers]
        if None in labels:
            continue
        complete += 1
        same.append(len(set(labels)) == 1)
        for answer, label in zip(answers, labels):
            letter_of = {name: letter for letter, name in answer["options"].items()}
            positions[letter_of[label]] += 1
            by_position.setdefault(letter_of[target["label"]], []).append(label == target["label"])
    total = sum(positions.values())
    shares = {letter: ratio(positions[letter], total) for letter in ("A", "B", "C")}
    return {
        "targets": complete,
        "order_agreement": ratio(sum(same), len(same)),
        "answer_position_share": shares,
        # Zero when letters are used equally, two thirds when one letter is always chosen.
        "position_bias": sum(abs(s - 1 / 3) for s in shares.values()) / 2 if total else None,
        "accuracy_when_correct_option_is": {k: mean(v) for k, v in sorted(by_position.items())},
    }
