"""Historical SGNS drift, affective probes and context representations."""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import normalize

from .metrics import fit_rotation
from .sources import TARGET, words

POSITIVE = "good lovely excellent fortunate pleasant delightful perfect loved love happy".split()
NEGATIVE = "bad horrible poor unfortunate unpleasant disgusting evil hated hate unhappy".split()


def lookup(state, vocabulary):
    index, vectors = state
    return vectors[[index[word] for word in vocabulary]]


def affective_probes(state, modern, excluded):
    index, vectors = state
    pos = lookup(state, [w for w in POSITIVE if w in index])
    neg = lookup(state, [w for w in NEGATIVE if w in index])
    if min(len(pos), len(neg)) < 5:
        raise ValueError("Insufficient historical polarity seed coverage")
    # Comparisons to fixed words within each decade are invariant to global rotation.
    axis = vectors @ (pos.mean(axis=0) - neg.mean(axis=0))
    training = sorted(set(modern.index).intersection(index).difference(excluded))
    ridge = Ridge(alpha=1.0).fit(lookup(state, training), modern.loc[training].to_numpy() - 5)
    return {"axis": axis, "ridge": ridge.predict(vectors)}, len(training)


def static_scores(early, late, early_year, late_year, frequencies, excluded, targets):
    common = set(early[0]).intersection(late[0])
    eligible = common.difference(excluded)
    anchors = []
    for word in eligible:
        if not word.isascii() or not word.isalpha():
            continue
        freq = frequencies.get(word, {})
        a, b = freq.get(early_year, 0), freq.get(late_year, 0)
        if min(a, b) > 0:
            anchors.append((-(a * b) ** 0.5, word))
    ordered = [word for _, word in sorted(anchors)]
    target = sorted(common.intersection(targets))
    a, b = lookup(early, target), lookup(late, target)
    metrics = {"released": 1 - np.einsum("ij,ij->i", a, b)}
    offsets = {}
    for label, pool, centered in (
        ("procrustes_2000", ordered[:2000], False),
        ("procrustes_6000", ordered[:6000], False),
        ("procrustes_centered_6000", ordered[:6000], True),
        ("procrustes_midfreq_2000", ordered[2000:4000], False),
    ):
        anchor_a, anchor_b = lookup(early, pool), lookup(late, pool)
        rotation = fit_rotation(anchor_a, anchor_b, centered)
        test_a, test_b = a, b
        if centered:
            test_a = normalize(a - anchor_a.mean(axis=0))
            test_b = normalize(b - anchor_b.mean(axis=0))
        metrics[label] = 1 - np.einsum("ij,ij->i", test_a @ rotation, test_b)
        offsets[label] = len(pool)
    # Use the same candidate pool in both decades. Nearest-neighbour overlap needs no alignment.
    neighbors = ordered[:6000]
    similarity_a = a @ lookup(early, neighbors).T
    similarity_b = b @ lookup(late, neighbors).T
    first = np.argpartition(similarity_a, -25, axis=1)[:, -25:]
    second = np.argpartition(similarity_b, -25, axis=1)[:, -25:]
    intersections = np.array([len(set(x).intersection(y)) for x, y in zip(first, second)])
    metrics["neighbor_turnover"] = 1 - intersections / (50 - intersections)
    return {key: dict(zip(target, values)) for key, values in metrics.items()}, offsets


def tokenize_context(text):
    return [word for word in words(text) if word != TARGET]


def lexical_vectors(texts, analyzer="word"):
    if analyzer == "word":
        model = TfidfVectorizer(tokenizer=tokenize_context, token_pattern=None, ngram_range=(1, 2),
                                stop_words=None, sublinear_tf=True, min_df=1, dtype=np.float32)
    else:
        texts = [text.replace(TARGET, " ") for text in texts]
        model = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), sublinear_tf=True,
                                min_df=1, dtype=np.float32)
    return model.fit_transform(texts)


def pooled_vectors(texts, state):
    index, vectors = state
    result = np.zeros((len(texts), vectors.shape[1]), dtype=np.float32)
    for ix, text in enumerate(texts):
        tokens = [index[word] for word in tokenize_context(text) if word in index]
        if tokens:
            result[ix] = vectors[tokens].mean(axis=0)
    return normalize(result)


def lexical_valence(text, lexicon):
    tokens = tokenize_context(text)
    ratings = [lexicon[word] for word in tokens if word in lexicon]
    return float(np.mean(ratings)) if ratings else np.nan


class MiniLM:
    """CPU inference with mean pooling from the pinned generic sentence encoder."""

    def __init__(self, directory):
        from onnxruntime import InferenceSession, SessionOptions
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding()
        options = SessionOptions()
        options.intra_op_num_threads = 3
        options.inter_op_num_threads = 1
        self.session = InferenceSession(str(directory / "model.onnx"), options, ["CPUExecutionProvider"])

    def encode(self, texts, batch_size=48):
        vectors = []
        for start in range(0, len(texts), batch_size):
            batch = [text.replace(TARGET, "[MASK]") for text in texts[start:start + batch_size]]
            encodings = self.tokenizer.encode_batch(batch)
            ids = np.array([item.ids for item in encodings], dtype=np.int64)
            attention = np.array([item.attention_mask for item in encodings], dtype=np.int64)
            type_ids = np.array([item.type_ids for item in encodings], dtype=np.int64)
            hidden, = self.session.run(
                ["last_hidden_state"],
                {"input_ids": ids, "attention_mask": attention, "token_type_ids": type_ids},
            )
            pooled = np.einsum("btd,bt->bd", hidden, attention.astype(np.float32))
            vectors.append(normalize(pooled))
        return np.concatenate(vectors)
