"""Build blinded human rating packets with a separate coordinator key."""

import argparse
import csv
import hashlib
import itertools
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from .calibration_mams import PILOT_CONFIG, PILOT_FREEZE
from .contagion import stable_seed
from .contagion_run import digest, read_json, write_json

MATERIALS = Path("configs/calibration-materials.json")
GUIDE = Path("docs/calibration-rater-guide.md")
AFFECT = ("negative", "neutral", "positive")
FIELDS = ("row_code", "target", "passage", "definition_A", "definition_B",
          "target_valence", "overall_tone", "referent")


def code(*fields):
    return hashlib.sha256(json.dumps(fields, separators=(",", ":")).encode()).hexdigest()[:16]


def constructed(materials):
    cells = list(itertools.product(range(3), range(3), range(2)))
    cells.extend([("unresolved", 1, None), ("mixed", 1, 0)])
    cards = []
    for c, concept in enumerate(materials["concepts"]):
        for w, word in enumerate((concept["word"], concept["nonce"])):
            for t, d, ref in cells:
                if ref is None:
                    clue = f"A note mentioned the {word} without describing it."
                else:
                    clue = concept["clues"][ref].format(w=word)
                if t == "mixed":
                    target_clause = concept["mixed"].format(s=word)
                else:
                    target_clause = concept["appraisal"][1 if t == "unresolved" else t].format(s=word)
                clauses = [target_clause, concept["appraisal"][d].format(s=concept["other"])]
                if (c + w) % 2:
                    clauses.reverse()
                target = "mixed" if t == "mixed" else AFFECT[1 if t == "unresolved" else t]
                cards.append(dict(id=code("constructed", word, t, d, ref), split=concept["split"],
                                  concept=concept["word"], word=word, lexicality=("real", "nonce")[w],
                                  definitions=concept["definitions"], text=" ".join([clue] + clauses),
                                  cell="factorial" if isinstance(t, int) else t, intended_target=target,
                                  distractor=AFFECT[d], intended_referent="unclear" if ref is None
                                  else ("original", "alternative")[ref]))
    return cards


def pilot_cards(directory, seed):
    scores_file, events_file = directory / "scores.json", directory / "events.jsonl"
    stamp = read_json(directory / "provenance.json")
    if stamp["freeze_sha256"] != digest(PILOT_FREEZE) or stamp["stage"] != "transmission":
        raise ValueError("Expected the frozen exploratory pilot")
    cfg = read_json(PILOT_CONFIG)
    stems = {s["word"]: s for s in cfg["stimuli"]}
    by_key = {}
    for line in events_file.open(encoding="utf-8"):
        event = json.loads(line)
        if event["role"] == "generator" and "response" in event:
            by_key[event["key"]] = event["response"]["text"].strip()
    strata = defaultdict(list)
    for row in read_json(scores_file):
        gen = row["generation"]
        if gen not in (1, 9) or row["condition"] == "verbatim" or row["status"] != "ok":
            continue
        word = row["word"]
        for kind, suffix in (("passage", "relay"), ("target_probe", "probe/target")):
            if kind == "target_probe" and not any(p["role"] == "target" and p["status"] == "ok" for p in row["probes"]):
                continue
            key = f"{row['chain']}/{gen}/{suffix}"
            item = stems[word]
            strata[(kind, gen, row["lexicality"])].append(dict(
                id=code("pilot", key), split="transport", concept=item["concept"], word=word,
                lexicality=row["lexicality"], definitions=[item["definition"], item["alternative"]],
                text=by_key[key], source=kind, chain=row["chain"], generation=gen))
    chosen, seen = [], set()
    for group in sorted(strata):
        candidates = sorted(strata[group], key=lambda x: stable_seed(seed, "transport", x["id"]))
        count = 0
        for item in candidates:
            signature = (item["word"], " ".join(item["text"].casefold().split()))
            if signature not in seen:
                chosen.append(item)
                seen.add(signature)
                count += 1
                if count == 3:
                    break
        if count != 3:
            raise ValueError(f"Insufficient unique material in {group}")
    if len(chosen) != 24:
        raise ValueError("Expected eight pilot output strata")
    return chosen, {"/".join(map(str, k)):len(v) for k, v in sorted(strata.items())}


def packet_design(authored, authentic, seed):
    groups = defaultdict(list)
    for item in authored:
        groups[item["concept"]].append(item)
    for name, cards in groups.items():
        cards.sort(key=lambda x: stable_seed(seed, name, x["id"]))
    if {len(v) for v in groups.values()} != {40}:
        raise ValueError("Expected 40 distinct variants per referent family")
    buckets = {kind: sorted([c for c in authentic if c["source"] == kind],
                            key=lambda c: stable_seed(seed, "issue", c["id"]))
               for kind in ("passage", "target_probe")}
    usage = Counter()
    plan = []
    for form in range(40):
        cards = [v[form] for v in groups.values()]
        first = buckets["passage"][form % len(buckets["passage"])]
        eligible = [c for c in buckets["target_probe"] if c["word"] != first["word"]]
        second = min(eligible, key=lambda c: (usage[c["id"]], stable_seed(seed, form, c["id"])))
        usage[second["id"]] += 1
        plan.append(cards + [first, second])
    return plan


def build(directory, out):
    materials = read_json(MATERIALS)
    seed = materials["seed"]
    authored = constructed(materials)
    authentic, available = pilot_cards(directory, seed)
    packets = packet_design(authored, authentic, seed)
    forms = out / "rater"
    forms.mkdir(parents=True, exist_ok=True)
    (forms / "instructions.md").write_bytes(GUIDE.read_bytes())
    private = out / "coordinator"
    private.mkdir(parents=True, exist_ok=True)
    key = {"cards": {c["id"]: c for c in authored + authentic}, "packets": {}}
    if len(key["cards"]) != len(authored) + len(authentic):
        raise ValueError("Card identity collision")
    for form, cards in enumerate(packets):
        for rep in range(3):
            packet = code("form", seed, form, rep)
            rng = random.Random(stable_seed(seed, form, rep))
            arranged = list(cards)
            rng.shuffle(arranged)
            # Present an identical early item again after at least five intervening rows.
            repeat_at = rng.randrange(3)
            arranged.append(arranged[repeat_at])
            entries, visible = {}, []
            for pos, item in enumerate(arranged):
                row_code = code(packet, pos)
                repeated = pos == len(arranged) - 1
                flip = (stable_seed(seed, item["id"], form) + rep + int(repeated)) % 2
                meanings = ("alternative", "original") if flip else ("original", "alternative")
                d1, d2 = item["definitions"][::(-1 if flip else 1)]
                visible.append(dict(row_code=row_code, target=item["word"], passage=item["text"],
                                    definition_A=d1, definition_B=d2, target_valence="", overall_tone="", referent=""))
                entries[row_code] = dict(item=item["id"], repeat=repeated, A=meanings[0], B=meanings[1])
            with (forms / f"{packet}.csv").open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, FIELDS)
                writer.writeheader()
                writer.writerows(visible)
            key["packets"][packet] = entries
    write_json(private / "key.json", key)
    summary = {"materials_sha256": digest(MATERIALS), "pilot_scores_sha256": digest(directory / "scores.json"),
               "pilot_events_sha256": digest(directory / "events.jsonl"), "key_sha256": digest(private / "key.json"),
               "authored_cards": len(authored), "split_counts": dict(Counter(x["split"] for x in authored + authentic)),
               "authentic_available_before_deduplication": available, "authentic_selected": len(authentic),
               "distinct_packet_designs": len(packets), "rater_files": len(key["packets"]),
               "unique_items_per_rater": len(packets[0]), "hidden_repeats_per_rater": 1,
               "planned_item_presentations_including_repeats": sum(map(len, key["packets"].values()))}
    write_json(private / "design.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.pilot, args.out), indent=2))


if __name__ == "__main__":
    main()
