"""Readers for the pinned upstream files. Never write raw rows to public outputs."""

import csv
import hashlib
import io
import json
import pickle
import re
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize

TOKEN = re.compile(r"[a-z]+(?:'[a-z]+)?")
TARGET = "targetplaceholder"


def words(text):
    return TOKEN.findall(text.casefold())


def mask_target(text, start, end, flank=300):
    if not 0 <= start < end <= len(text):
        raise ValueError("Invalid target offsets")
    return f"{text[max(0, start - flank):start]} {TARGET} {text[end:end + flank]}"


class PlainPickle(pickle.Unpickler):
    """Read only built-in containers from the original Python 2 artifacts."""

    def find_class(self, module, name):
        if (module, name) == ("collections", "defaultdict"):
            return defaultdict
        if module in ("__builtin__", "builtins") and name in ("int", "dict", "float"):
            return {"int": int, "dict": dict, "float": float}[name]
        if (module, name) == ("numpy.core.multiarray", "scalar"):
            return np._core.multiarray.scalar
        if (module, name) == ("numpy", "dtype"):
            return np.dtype
        raise pickle.UnpicklingError(f"Unexpected globals in HistWords data: {module}.{name}")


def plain_pickle(file):
    return PlainPickle(file, encoding="latin1").load()


def histwords(path, year):
    with ZipFile(path) as archive:
        with archive.open(f"sgns/{year}-vocab.pkl") as file:
            vocab = plain_pickle(file)
        with archive.open(f"sgns/{year}-w.npy") as file:
            vectors = np.load(io.BytesIO(file.read()), allow_pickle=False).astype(np.float32)
    if len(vocab) != len(vectors) or len(vocab) != len(set(vocab)):
        raise ValueError(f"Invalid HistWords vocabulary for {year}")
    vectors = normalize(vectors)
    return {word: ix for ix, word in enumerate(vocab) if np.any(vectors[ix])}, vectors


def read_gold(path):
    return pd.read_csv(path, sep="\t", names=["word", "valence", "arousal", "dominance"]).set_index("word")


def read_warriner(path):
    return pd.read_csv(path, usecols=["Word", "V.Mean.Sum"]).set_index("Word")["V.Mean.Sum"]


def read_socialsent(directory):
    scores = {}
    for file in sorted(directory.glob("SocialSent-historical_*.tsv")):
        year = int(file.stem.rsplit("_", 1)[1])
        scores[year] = pd.read_csv(file, sep="\t", names=["word", "score"]).set_index("word")["score"]
    if not {1850, 1860, 1990, 2000}.issubset(scores):
        raise ValueError("SocialSent files lack the documented endpoint decades")
    return scores


def dwug(path, root="dwug_en"):
    def rows(archive, file):
        with archive.open(f"{root}/{file}.csv") as source:
            return list(csv.DictReader(io.TextIOWrapper(source, encoding="utf-8"), delimiter="\t", quoting=csv.QUOTE_NONE))

    with ZipFile(path) as archive:
        stats = rows(archive, "stats/opt/stats_groupings")
        for item in sorted(stats, key=lambda row: row["lemma"]):
            target = item["lemma"]
            uses = rows(archive, f"data/{target}/uses")
            judgments = rows(archive, f"data/{target}/judgments")
            clusters = rows(archive, f"clusters/opt/{target}")
            yield item, uses, judgments, {row["identifier"]: int(row["cluster"]) for row in clusters}


def gwsd(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()
