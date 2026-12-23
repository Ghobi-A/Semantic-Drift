"""Optional paid extension: ask Claude models the same questions through the Message Batches API.

Nothing else in the study imports or calls this file. `estimate` is offline and free. `submit` spends money, needs
your own credentials, and refuses to start unless `--max-usd` covers the worst case, in which every answer uses its
whole token allowance. No fallback model is requested, because an answer from a different model would be mislabelled.
"""

import argparse
from pathlib import Path
import re

from .contagion_run import digest, read_json, write_json
from .target_data import CONFIG, check_freeze, load_passages
from .target_judges import requests

ANSWER = re.compile(r"\W*([ABC])(?:\W*|[.):]\s.+)", re.DOTALL)


def parse(text):
    """The chosen letter, or None when the reply is anything other than one answer."""
    match = ANSWER.fullmatch(text.strip())
    return match.group(1) if match else None


def plan(source, data, model, prompt, cfg, limit=None):
    """The batch requests and the key that maps each one back to a target and an option order."""
    if limit and source != "mams-val":
        raise ValueError("Partial runs are only allowed on the validation split")
    batch, key = [], {}
    settings = cfg["claude"]
    for i, (identity, order, messages, options) in enumerate(
            requests(load_passages(source, data)[:limit], prompt, cfg["order_seed"])):
        key[f"r{i}"] = {"target": identity, "order": order, "options": options}
        batch.append({"custom_id": f"r{i}", "params": {
            "model": model, "max_tokens": settings["max_tokens"], "system": messages[0]["content"],
            "messages": messages[1:], "output_config": {"effort": settings["effort"]}}})
    return batch, key


def cost(batch, model, cfg, output_tokens):
    """US dollars at the pinned batch price, assuming three characters per input token plus 30 tokens of framing."""
    price = cfg["claude"]["usd_per_million_tokens"][model]
    characters = sum(len(r["params"]["system"]) + len(r["params"]["messages"][0]["content"]) for r in batch)
    spend = (characters / 3 + 30 * len(batch)) * price["input"] + len(batch) * output_tokens * price["output"]
    return spend * cfg["claude"]["batch_discount"] / 1e6


def paths(out, source, model, prompt):
    stem = f"{source}.{model}.{prompt}"
    return out / "batches" / f"{stem}.json", out / f"{stem}.json"


def submit(args, cfg):
    freeze = None if args.source == "mams-val" else check_freeze()
    batch, key = plan(args.source, args.data, args.model, args.prompt, cfg, args.limit)
    worst = cost(batch, args.model, cfg, cfg["claude"]["max_tokens"])
    print(f"{len(batch)} requests, at most ${worst:.2f}")
    if args.max_usd < worst:
        raise SystemExit(f"Not sent: the worst case is above your ${args.max_usd:.2f} cap. Nothing was charged.")
    record, _ = paths(args.out, args.source, args.model, args.prompt)
    if record.exists():
        raise SystemExit(f"{record} exists, so this batch may already be paid for. Run collect, or check the Console.")
    import anthropic

    client = anthropic.Anthropic()
    record.parent.mkdir(parents=True, exist_ok=True)
    entry = {"method": args.model, "kind": "claude", "source": args.source, "prompt": args.prompt,
             "limit": args.limit, "freeze_sha256": freeze, "config_sha256": digest(CONFIG),
             "worst_case_usd": worst, "batch": None, "key": key}
    # Written first, so a crash between sending and saving cannot lead to paying twice.
    write_json(record, entry)
    entry["batch"] = client.messages.batches.create(requests=batch).id
    write_json(record, entry)
    print(f"sent {entry['batch']}. Most batches finish within an hour. Then run collect.")


def collect(args, cfg):
    record, target = paths(args.out, args.source, args.model, args.prompt)
    entry = read_json(record)
    if entry["batch"] is None:
        raise SystemExit("The batch id was never saved. Look for the batch in the Console.")
    import anthropic

    client = anthropic.Anthropic()
    status = client.messages.batches.retrieve(entry["batch"]).processing_status
    if status != "ended":
        raise SystemExit(f"Batch {entry['batch']} is {status}. Try again later.")
    answers, usage, unanswered = {}, {"input": 0, "output": 0}, {}
    for line in client.messages.batches.results(entry["batch"]):
        reason = line.result.type
        if reason == "succeeded":
            message = line.result.message
            usage["input"] += message.usage.input_tokens
            usage["output"] += message.usage.output_tokens
            reason = message.stop_reason
            if reason == "end_turn":
                answers[line.custom_id] = parse("".join(b.text for b in message.content if b.type == "text"))
                reason = None if answers[line.custom_id] else "unparsed"
        if reason:
            unanswered[reason] = unanswered.get(reason, 0) + 1
    items = {}
    for identity, ask in sorted(entry.pop("key").items(), key=lambda pair: int(pair[0][1:])):
        items.setdefault(ask["target"], []).append(
            {"options": ask["options"], "label": ask["options"].get(answers.get(identity))})
    price = cfg["claude"]["usd_per_million_tokens"][args.model]
    spent = sum(usage[k] * price[k] for k in usage) * cfg["claude"]["batch_discount"] / 1e6
    write_json(target, {**entry, "tokens": usage, "usd": spent, "unanswered": unanswered, "items": items})
    read = sum(letter is not None for letter in answers.values())
    print(f"{target}: {read} answers, unanswered: {unanswered or 'none'}, ${spent:.2f} at the pinned prices")


def estimate(args, cfg):
    table = {}
    for model in cfg["claude"]["usd_per_million_tokens"]:
        for prompt in cfg["prompts"]:
            batch, _ = plan(args.source, args.data, model, prompt, cfg)
            table[f"{model}.{prompt}"] = {
                "requests": len(batch),
                **{f"usd_at_{n}_output_tokens": round(cost(batch, model, cfg, n), 2)
                   for n in (300, 800, cfg["claude"]["max_tokens"])}}
    keys = [k for k in next(iter(table.values()))]
    report = {"source": args.source, "prices_checked": cfg["claude"]["prices_checked"],
              "assumptions": "Batch prices. Three characters per input token plus 30 tokens per request. Output tokens are "
                             "assumed, not measured. The last column is the most the token limit allows.",
              "runs": table, "total": {k: round(sum(row[k] for row in table.values()), 2) for k in keys}}
    for name, row in {**table, "total": report["total"]}.items():
        print(name, row)
    if args.out:
        write_json(args.out, report)


def main():
    cfg = read_json(CONFIG)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("estimate", "submit", "collect"):
        command = commands.add_parser(name)
        command.add_argument("--data", type=Path, required=True)
        command.add_argument("--source", choices=("mams-val", "mams-test", "unseen"), default="mams-test")
        command.add_argument("--out", type=Path, required=name != "estimate")
        if name != "estimate":
            command.add_argument("--model", choices=tuple(cfg["claude"]["usd_per_million_tokens"]), required=True)
            command.add_argument("--prompt", choices=tuple(cfg["prompts"]), default=cfg["primary_prompt"])
        if name == "submit":
            command.add_argument("--limit", type=int, help="first N passages, validation split only")
            command.add_argument("--max-usd", type=float, required=True, help="refuse to send if this could be exceeded")
    args = parser.parse_args()
    {"estimate": estimate, "submit": submit, "collect": collect}[args.command](args, cfg)


if __name__ == "__main__":
    main()
