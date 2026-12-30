"""Reader study: does AI editing flatten the feeling a word picks up from what people read?

Allocation uses the standard library. The analysis and the precision simulation need numpy and scipy.
Nothing here contacts participants or a model. No human data exist.
"""

import argparse
import csv
from functools import partial
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random

CONFIG = Path(__file__).resolve().parents[1] / "configs/reader-study.json"
FIELDS = ("person", "position", "word", "tone", "source", "version")


def load_config(path=CONFIG):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def allocate_readers(readers, words, seed):
    """Stage 2. Each reader meets every word once: four words in each tone-by-editor cell.

    Within a block of eight readers, every word appears in each of its eight versions exactly once.
    """
    if readers < 8 or readers % 8 or len(words) % 8:
        raise ValueError("readers and words must both be multiples of eight")
    generator, rows = random.Random(seed), []
    for start in range(0, readers, 8):
        order = generator.sample(words, len(words))
        for g in range(8):
            mine = []
            for j, word in enumerate(order):
                v = (g + j) % 8
                mine.append((word, ("cold", "warm")[v >> 1 & 1], 1 + (v >> 2), ("human", "ai")[v & 1]))
            generator.shuffle(mine)
            rows += [dict(zip(FIELDS, (start + g + 1, i, *item))) for i, item in enumerate(mine, 1)]
    return rows


def allocate_raters(raters, words, seed):
    """Stage 1. Each rater sees two packets per word, one warm and one cold, never two versions of one packet.

    Within a block of twelve raters, every version of every packet is rated exactly twice.
    """
    if raters < 12 or raters % 12:
        raise ValueError("raters must be a multiple of twelve")
    versions, generator, rows = ("original", "human", "ai"), random.Random(seed), []
    for start in range(0, raters, 12):
        order = generator.sample(words, len(words))
        for g in range(12):
            mine = []
            for j, word in enumerate(order):
                mine.append((word, "warm", 1 + (g + j) % 2, versions[(g // 2 + j) % 3]))
                mine.append((word, "cold", 1 + (g + g // 6 + j) % 2, versions[(g // 2 + j + 1) % 3]))
            generator.shuffle(mine)
            rows += [dict(zip(FIELDS, (start + g + 1, i, *item))) for i, item in enumerate(mine, 1)]
    return rows


def _codes(values):
    import numpy as np
    return np.unique(np.asarray(values), return_inverse=True)[1]


def _within(x, groups):
    """Remove group means for every grouping (alternating projections)."""
    import numpy as np
    x = np.array(x, float)
    sizes = [np.bincount(g) for g in groups]
    for _ in range(500):
        largest = 0.0
        for g, n in zip(groups, sizes):
            shift = np.bincount(g, x) / n
            x -= shift[g]
            largest = max(largest, np.abs(shift).max())
        if largest < 1e-8:
            return x
    raise ValueError("group means did not converge; the design is not connected")


def _regress(y, columns, absorb, clusters):
    """Least squares with absorbed groups and errors clustered by person and by word."""
    import numpy as np
    y = _within(y, absorb)
    x = np.column_stack([_within(c, absorb) for c in columns])
    bread = np.linalg.inv(x.T @ x)
    beta = bread @ (x.T @ y)
    scores = x * (y - x @ beta)[:, None]

    def variance(g):
        n = g.max() + 1
        s = np.column_stack([np.bincount(g, scores[:, k], n) for k in range(x.shape[1])])
        return np.diag(bread @ (s.T @ s) @ bread) * n / (n - 1)

    person, word = clusters
    both = _codes(person * (word.max() + 1) + word)
    one, two = variance(person), variance(word)
    # The two-way formula can fall below either one-way error in small samples. Use the largest.
    return beta, np.sqrt(np.maximum.reduce([one + two - variance(both), one, two]))


def estimate(person, word, tone, source, version, rating):
    """Flattening, overall shift and the human-edited warm-cold gap, each with a two-way clustered error.

    flattening = (warm - cold after human editing) - (warm - cold after AI editing). Positive: AI mutes feeling.
    shift = AI minus human editing, averaged over tones. Positive: AI makes words feel better.
    """
    import numpy as np
    from scipy.stats import t
    person, word, version, tone = _codes(person), _codes(word), np.asarray(version), np.asarray(tone)
    rating = np.asarray(rating, float)
    warm, ai = (tone == "warm") - 0.5, (version == "ai") - 0.5
    packet = _codes(word * 4 + (tone == "warm") * 2 + _codes(source))
    pair = np.isin(version, ("human", "ai"))
    beta, error = _regress(rating[pair], [-ai[pair] * warm[pair], ai[pair]],
                           [_codes(person[pair]), _codes(packet[pair])], (_codes(person[pair]), word[pair]))
    only = version == "human"
    gap, gap_error = _regress(rating[only], [warm[only]], [_codes(person[only]), word[only]],
                              (_codes(person[only]), word[only]))
    df = word.max()
    result = {}
    for name, b, s in (("flattening", beta[0], error[0]), ("shift", beta[1], error[1]),
                       ("human_gap", gap[0], gap_error[0])):
        half = t.ppf(0.975, df) * s
        result[name] = {"estimate": float(b), "low": float(b - half), "high": float(b + half),
                        "p": float(2 * t.sf(abs(b) / s, df))}
    result["flattening_share"] = result["flattening"]["estimate"] / result["human_gap"]["estimate"]
    return result


# Spread on the 0-100 scale. Warriner et al. (2013) report an average rater SD of 1.68 on a 1-9 scale, which is 21
# here. It is split into 8 between people and 19.4 within. The other values are assumptions, not estimates.
SPREAD = {"person": 8, "word": 8, "person_tone": 4, "packet": 5, "version": 2, "noise": 19.4}


def simulate(rows, gap, share, spread, generator, returning=1.0):
    """Made-up ratings for one study in which AI editing removes `share` of the warm-cold gap."""
    import numpy as np
    keep = generator.random(max(r["person"] for r in rows) + 1) < returning
    rows = [r for r in rows if keep[r["person"]]]
    columns = {k: np.array([r[k] for r in rows]) for k in ("person", "word", "tone", "source", "version")}
    person, word = _codes(columns["person"]), _codes(columns["word"])
    warm, ai = (columns["tone"] == "warm") - 0.5, columns["version"] == "ai"
    packet = _codes(word * 4 + (warm > 0) * 2 + columns["source"] - 1)
    version = _codes(packet * 3 + _codes(columns["version"]))
    draw = lambda sd, g: generator.normal(0, sd, g.max() + 1)[g]
    rating = (50 + draw(spread["person"], person) + draw(spread["word"], word) + draw(spread["packet"], packet)
              + draw(spread["version"], version) + warm * (gap + draw(spread["person_tone"], person))
              - warm * ai * gap * share * (1 + draw(0.25, word))
              + generator.normal(0, spread["noise"], len(rows)))
    return {**columns, "rating": rating}


def _one(stage, count, gap, share, spread, returning, words, seed):
    import numpy as np
    rows = (allocate_raters if stage == 1 else allocate_readers)(count, words, seed)
    found = estimate(**simulate(rows, gap, share, spread, np.random.default_rng(seed), returning))
    return (found["flattening"]["estimate"], found["flattening"]["p"], found["flattening_share"],
            found["human_gap"]["estimate"], found["flattening"]["high"] - found["flattening"]["low"])


def scenario(pool, replicates, words, alpha, stage, count, gap, share, spread=SPREAD, returning=1.0):
    from statistics import mean
    task = partial(_one, stage, count, gap, share, spread, returning, words)
    found = list(pool.map(task, range(replicates), chunksize=20))
    return {"stage": stage, "people": count, "returning": returning, "true_gap": gap, "true_share_removed": share,
            "true_flattening": gap * share, "mean_estimate": mean(f[0] for f in found),
            "half_width_95": mean(f[4] for f in found) / 2,
            "chance_detected": mean(f[0] > 0 and f[1] < alpha for f in found),
            "chance_any_claim": mean(f[1] < alpha for f in found),
            "chance_share_at_least_a_third": mean(f[2] >= 1 / 3 for f in found)}


def precision(cfg, replicates):
    words = [w["word"] for w in cfg["words"]]
    # The one-week test is only made if the immediate one succeeds, so both can use the full level.
    level = cfg["alpha"]
    tone = {**SPREAD, "noise": 18, "version": 4, "packet": 8}
    noisy = {**SPREAD, "version": 4}
    with ProcessPoolExecutor() as pool:
        run = partial(scenario, pool, replicates, words)
        return {
            "note": "Simulated ratings only. No person or model has been tested.",
            "replicates": replicates, "spread": SPREAD, "stage_1_spread": tone,
            "test_level": level,
            "stage_1": [run(level, 1, cfg["stage_1"]["raters"], 40, s, tone) for s in (0, 0.1, 0.2, 1 / 3, 0.5)],
            "stage_2_now": [run(level, 2, n, 14, s) for n in (120, cfg["stage_2"]["readers"], 400)
                            for s in (0, 0.2, 1 / 3, 0.5)],
            "stage_2_after_a_week": [run(level, 2, cfg["stage_2"]["readers"], 10, s, returning=0.8)
                                     for s in (0, 0.2, 1 / 3, 0.5)],
            "stage_2_noisier_edits": [run(level, 2, cfg["stage_2"]["readers"], 14, s, noisy)
                                     for s in (0, 1 / 3, 0.5)],
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("raters", "readers"):
        commands.add_parser(name, help=f"write the allocation for {name}").add_argument("--out", type=Path, required=True)
    sub = commands.add_parser("precision", help="simulate power; uses no real data")
    sub.add_argument("--out", type=Path, required=True)
    sub.add_argument("--replicates", type=int, default=600)
    sub = commands.add_parser("analyse", help="analyse one session's ratings")
    sub.add_argument("--ratings", type=Path, required=True, help="CSV with person, word, tone, source, version, rating")
    args, cfg = parser.parse_args(), load_config()
    words = [w["word"] for w in cfg["words"]]
    if args.command == "analyse":
        with args.ratings.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        names = ("person", "word", "tone", "source", "version")
        print(json.dumps(estimate(**{k: [r[k] for r in rows] for k in names},
                                  rating=[float(r["rating"]) for r in rows]), indent=2))
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.command == "precision":
        report = precision(cfg, args.replicates)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        for key in ("stage_1", "stage_2_now", "stage_2_after_a_week", "stage_2_noisier_edits"):
            for row in report[key]:
                print(key, {k: round(v, 3) for k, v in row.items() if k != "stage"})
        return
    rows = (allocate_raters(cfg["stage_1"]["raters"], words, cfg["seed"]) if args.command == "raters"
            else allocate_readers(cfg["stage_2"]["readers"], words, cfg["seed"]))
    with args.out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, FIELDS)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
