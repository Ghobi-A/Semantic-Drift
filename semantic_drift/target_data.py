"""Fetch, load and freeze the materials of the judge target-attribution study.

A passage holds one or more targets. Each target carries its human label, when one exists, and the labels of
whatever else the passage evaluates. The second field is what makes spillover measurable.
"""

import argparse
from pathlib import Path
from urllib.request import urlopen

from .calibration_mams import CLASSES, PILOT_CONFIG, PILOT_FREEZE, read_split
from .calibration_panel import MATERIALS, constructed
from .contagion_run import digest, read_json, write_json

CONFIG = Path("configs/judge-target-study.json")
FREEZE = Path("configs/judge-target-freeze.json")
UNSEEN = Path("configs/judge-target-unseen.json")
FROZEN = (
    "protocols/judge-target-study.md", "configs/judge-target-study.json", "configs/judge-target-unseen.json",
    "configs/target-calibration.json", "configs/calibration-materials.json", "configs/contagion-freeze.json",
    "configs/contagion-pilot.json", "configs/judge-target-requirements.txt", "docs/judge-target-rater-guide.md",
    "semantic_drift/calibration_mams.py", "semantic_drift/calibration_panel.py", "semantic_drift/contagion.py",
    "semantic_drift/contagion_run.py", "semantic_drift/local_model.py", "semantic_drift/target_analysis.py",
    "semantic_drift/target_baselines.py", "semantic_drift/target_claude.py", "semantic_drift/target_data.py",
    "semantic_drift/target_judges.py", "semantic_drift/target_metrics.py", "semantic_drift/target_ratings.py",
)
SOURCES = ("mams-val", "mams-test", "unseen", "authored")


def frozen_hashes():
    return {name: digest(Path(name)) for name in FROZEN}


def check_freeze():
    """Refuse to touch outcome data unless every frozen file is byte-identical to the registered version."""
    recorded = read_json(FREEZE)["sha256"]
    current = frozen_hashes()
    changed = sorted(name for name in recorded.keys() | current.keys() if recorded.get(name) != current.get(name))
    if changed:
        raise ValueError(f"Files differ from the registered study: {', '.join(changed)}. "
                         "Record a dated deviation before writing a new freeze.")
    return digest(FREEZE)


def passage(identity, text, targets):
    """Attach to every target the labels of the passage's other targets."""
    rows = []
    for j, target in enumerate(targets):
        others = [other["label"] for k, other in enumerate(targets) if k != j]
        rows.append({"id": f"{identity}/{j}", "neighbours": others, **target})
    return {"id": identity, "text": text, "targets": rows}


def load_passages(source, data=None):
    if source in ("mams-val", "mams-test"):
        benchmark = read_json(Path(read_json(CONFIG)["benchmark_config"]))
        split = source.split("-")[1]
        return [passage(f"{source}/{s['index']}", s["text"], s["aspects"])
                for s in read_split(Path(data) / "mams", split, benchmark)]
    if source == "unseen":
        return [passage(f"unseen/{item['id']}", item["text"],
                        [{"term": term, "label": None, "start": item["text"].index(term),
                          "end": item["text"].index(term) + len(term)} for term in item["targets"]])
                for item in read_json(UNSEEN)["passages"]]
    if source == "authored":
        # Fully crossed development cards only. The held-out families stay unscored until human ratings exist.
        return [{"id": card["id"], "text": card["text"], "family": card["concept"],
                 "targets": [{"id": f"authored/{card['id']}", "term": card["word"], "label": card["intended_target"],
                              "neighbours": [card["distractor"]]}]}
                for card in constructed(read_json(MATERIALS))
                if card["split"] == "development" and card["cell"] == "factorial"]
    raise ValueError(f"Unknown source {source}")


def download(url, path, expected):
    if path.exists() and digest(path) == expected:
        print(f"already present: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".part")
    print(f"downloading {url}", flush=True)
    with urlopen(url, timeout=60) as response, partial.open("wb") as file:
        while block := response.read(1 << 20):
            file.write(block)
    if digest(partial) != expected:
        partial.unlink()
        raise ValueError(f"Checksum mismatch for {url}")
    partial.replace(path)


def fetch(directory, models):
    benchmark = read_json(Path(read_json(CONFIG)["benchmark_config"]))
    root = benchmark["mams_repository"].replace("https://github.com/", "https://raw.githubusercontent.com/")
    for split, expected in benchmark["mams_atsa_xml_sha256"].items():
        download(f"{root}/{benchmark['mams_revision']}/data/MAMS-ATSA/raw/{split}.xml",
                 directory / "mams" / f"{split}.xml", expected)
    if models:
        pilot, freeze = read_json(PILOT_CONFIG), read_json(PILOT_FREEZE)
        for judge in read_json(CONFIG)["judges"].values():
            spec = pilot["models"][judge["pilot_role"]]
            download(f"https://huggingface.co/{spec['repository']}/resolve/{spec['revision']}/{spec['artifact']}",
                     directory / "models" / spec["file"], freeze["models_sha256"][judge["pilot_role"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    getter = commands.add_parser("fetch", help="download the pinned benchmark and, optionally, the two free judges")
    getter.add_argument("--data", type=Path, required=True)
    getter.add_argument("--models", action="store_true", help="also download about 2.2 GB of judge weights")
    commands.add_parser("check", help="confirm that every frozen file is unchanged")
    commands.add_parser("freeze", help="write the freeze manifest (before outcomes, or with a logged deviation)")
    args = parser.parse_args()
    if args.command == "fetch":
        fetch(args.data, args.models)
    elif args.command == "check":
        print("freeze verified:", check_freeze())
    else:
        write_json(FREEZE, {"study": read_json(CONFIG)["study"], "sha256": frozen_hashes()})


if __name__ == "__main__":
    main()
