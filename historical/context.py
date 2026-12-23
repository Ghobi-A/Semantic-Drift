"""Context-based drift and usage-to-definition comparisons."""

from collections import defaultdict
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon

from .embeddings import lexical_valence, lexical_vectors, pooled_vectors
from .metrics import bootstrap_clusters, bootstrap_rows, decompose_affect, spearman
from .sources import dwug, gwsd, mask_target

CONTEXT_METHODS = ("tfidf", "pooled_sgns", "minilm")


def cosine_gram(vectors):
    result = vectors @ vectors.T
    return result if isinstance(result, np.ndarray) else result.toarray()


def context_distances(gram, groups):
    left = np.flatnonzero(groups == 1)
    right = np.flatnonzero(groups == 2)
    if not len(left) or not len(right):
        return np.nan, np.nan
    across = gram[np.ix_(left, right)].mean()
    if min(len(left), len(right)) < 2:
        return float(1 - across), np.nan
    within = []
    for indexes in (left, right):
        block = gram[np.ix_(indexes, indexes)]
        within.append((block.sum(dtype=np.float64) - block.trace()) / (len(indexes) * (len(indexes) - 1)))
    return float(1 - across), float(np.mean(within) - across)


def masked_dwug(use):
    start, end = map(int, use["indexes_target_token"].split(":"))
    return mask_target(use["context"], start, end)


def edge_labels(rows, index):
    ratings = defaultdict(list)
    for row in rows:
        try:
            value = float(row["judgment"])
        except ValueError:
            continue
        if 1 <= value <= 4 and row["identifier1"] in index and row["identifier2"] in index:
            pair = tuple(sorted([index[row["identifier1"]], index[row["identifier2"]]]))
            if pair[0] != pair[1]:
                ratings[pair].append(value)
    pairs = sorted(ratings)
    gold = np.array([np.median(ratings[pair]) for pair in pairs])
    return np.asarray(pairs, dtype=int).reshape(-1, 2).T, gold


def permutation_pvalue(groups, strata, score, rng):
    observed = score(groups)
    if not np.isfinite(observed):
        return np.nan
    indexes_by_stratum = defaultdict(list)
    for ix, stratum in enumerate(strata):
        indexes_by_stratum[stratum].append(ix)
    values = []
    for _ in range(199):
        permuted = groups.copy()
        for indexes in indexes_by_stratum.values():
            permuted[indexes] = rng.permutation(groups[indexes])
        values.append(score(permuted))
    return (1 + np.count_nonzero(np.array(values) >= observed)) / (len(values) + 1)


def dwug_scores(path, state, minilm, modern, rng, root="dwug_en", excluded_usage_ids=frozenset()):
    result = []
    modern = modern.to_dict()
    for gold, uses, judgments, cluster_map in dwug(path, root):
        if excluded_usage_ids:
            uses = [use for use in uses if (gold["lemma"], use["identifier"]) not in excluded_usage_ids]
        index = {use["identifier"]: ix for ix, use in enumerate(uses)}
        groups = np.array([int(use["grouping"]) for use in uses])
        masked = [masked_dwug(use) for use in uses]
        clusters = np.array([cluster_map[use["identifier"]] for use in uses])
        genres = [use["identifier"].split("_", 1)[0] for use in uses]
        lemma, pos = gold["lemma"].rsplit("_", 1)
        if gold["grouping"] != "1_2" or (not excluded_usage_ids and set(groups) != {1, 2}):
            raise ValueError("Unexpected DWUG periods")
        older, newer, cross = [float(gold[key]) for key in ("EARLIER", "LATER", "COMPARE")]
        row = dict(
            target=gold["lemma"], lemma=lemma, pos=pos, n_uses=len(uses),
            graded=float(gold["change_graded"]), changed=int(gold["change_binary"]),
            human_relatedness=(older + newer) / 2 - cross,
        )
        pair_ids, human_pair = edge_labels(judgments, index)
        row["n_edges"] = len(human_pair)
        if excluded_usage_ids:
            senses = sorted(set(clusters) - {-1})
            counts = [[np.count_nonzero((clusters == sense) & (groups == era)) for sense in senses]
                      for era in (1, 2)]
            row["graded"] = float(jensenshannon(*counts, base=2)) if all(sum(n) for n in counts) else np.nan
            left, right = groups[pair_ids]
            partitions = [human_pair[(left == era) & (right == era)] for era in (1, 2)]
            across = human_pair[left != right]
            row["human_relatedness"] = (
                float(np.mean([part.mean() for part in partitions]) - across.mean())
                if min(len(partitions[0]), len(partitions[1]), len(across)) else np.nan
            )
        representations = (
            lexical_vectors(masked), pooled_vectors(masked, state), minilm.encode(masked),
        )
        for name, representation in zip(CONTEXT_METHODS, representations):
            gram = cosine_gram(representation)
            row[f"{name}_apd"], row[f"{name}_contrast"] = context_distances(gram, groups)
            row[f"{name}_wic"] = spearman(human_pair, gram[tuple(pair_ids)])
            if name == "minilm" and root == "dwug_en":
                row["minilm_genre_placebo_p"] = permutation_pvalue(
                    groups, genres, lambda assigned: context_distances(gram, assigned)[1], rng
                )

        affect = np.array([lexical_valence(text, modern) for text in masked])
        within, overall, coverage = decompose_affect(affect, groups, clusters)
        row.update(
            context_valence_within=within, context_valence_overall=overall,
            context_valence_coverage=coverage, n_lexical_uses=int(np.isfinite(affect).sum()),
        )
        if root == "dwug_en":
            strata = list(zip(genres, clusters, np.isfinite(affect)))
            row["within_valence_permutation_p"] = permutation_pvalue(
                groups, strata, lambda assigned: abs(decompose_affect(affect, assigned, clusters)[0]), rng
            )
        result.append(row)
    return pd.DataFrame(result).set_index("target")


def pair_cosines(matrix, n):
    if isinstance(matrix, np.ndarray):
        return np.einsum("ij,ij->i", matrix[:n], matrix[n:])
    return np.asarray(matrix[:n].multiply(matrix[n:]).sum(axis=1)).ravel()


def gwsd_scores(path, state, minilm, rng, draws):
    rows = gwsd(path)
    output = {}
    for source in ("oed", "janus"):
        entries = [row for row in rows if row["text_source"] == source]
        labels = [row for row in entries if any(1 <= r <= 4 for r in row["annotations"])]
        human = [np.median([r for r in row["annotations"] if 1 <= r <= 4]) for row in labels]
        masked = [mask_target(row["text"], row["start"], row["end"]) for row in labels]
        definitions = [row["definition"] for row in labels]
        texts = masked + definitions
        methods = {
            "word_tfidf": lexical_vectors(texts),
            "char_tfidf": lexical_vectors(texts, analyzer="char"),
            "pooled_sgns": pooled_vectors(texts, state),
            "minilm": minilm.encode(texts),
        }
        target_ratings = pd.DataFrame({
            "word": [row["lemma"] for row in labels],
            "usage": [(row["text"], row["start"], row["end"]) for row in labels],
            "definition": definitions, "human": human,
            "oed_reference": [row["oed_ground_truth"] for row in labels],
        })
        output[source] = {
            "rows": len(entries), "rated_rows": len(labels), "lemmas": int(target_ratings.word.nunique()),
            "unique_rated_usages": int(target_ratings.usage.nunique()),
            "years": [min(row["text_year"] for row in entries), max(row["text_year"] for row in entries)],
            "methods": {},
        }
        target_ratings["char_similarity"] = pair_cosines(methods["char_tfidf"], len(labels))
        human_reference = spearman(human, target_ratings["oed_reference"])
        output[source]["human_spearman_oed_reference"] = human_reference
        for name, vectors in methods.items():
            target_ratings["score"] = pair_cosines(vectors, len(labels))
            groups = [part[["human", "score"]].to_numpy() for _, part in target_ratings.groupby("word")]
            output[source]["methods"][name] = {
                "human_spearman_cluster_bootstrap": bootstrap_clusters(
                    groups, lambda data: spearman(*data.T), rng, draws
                ),
                "within_usage_ordering": within_usage(target_ratings, rng, draws),
                "zero_similarity_share": float(np.mean(target_ratings["score"] == 0)),
            }
        target_ratings["score"] = pair_cosines(methods["minilm"], len(labels))
        groups = [
            part[["human", "score", "char_similarity"]].to_numpy()
            for _, part in target_ratings.groupby("word")
        ]
        output[source]["minilm_minus_char_tfidf_spearman"] = bootstrap_clusters(
            groups, lambda data: spearman(data[:, 0], data[:, 1]) - spearman(data[:, 0], data[:, 2]),
            rng, draws,
        )
    if len(rows) != sum(item["rows"] for item in output.values()):
        raise ValueError("Unexpected GWSD source")
    return output


def within_usage(ratings, rng, draws):
    # Combine repeat annotation rows of the same definition before asking which definition wins.
    scores_by_lemma = defaultdict(list)
    unequal_pairs = 0
    for (lemma, _), usages in ratings.groupby(["word", "usage"]):
        candidates = usages.groupby("definition")[["human", "score"]].mean().to_numpy()
        scores = []
        for (human_a, pred_a), (human_b, pred_b) in combinations(candidates, 2):
            if human_a != human_b:
                ordering = (human_a - human_b) * (pred_a - pred_b)
                scores.append(1.0 if ordering > 0 else 0.5 if ordering == 0 else 0.0)
        if scores:
            scores_by_lemma[lemma].append(np.mean(scores))
            unequal_pairs += len(scores)
    values = [np.mean(scores) for scores in scores_by_lemma.values()]
    return {
        **bootstrap_rows(values, np.mean, rng, draws),
        "informative_usages": sum(map(len, scores_by_lemma.values())),
        "definition_pairs": unequal_pairs,
    }
