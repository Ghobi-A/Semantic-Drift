"""Statistics for aggregate benchmark comparisons and sensitivity checks."""

import numpy as np
from scipy.linalg import orthogonal_procrustes
from scipy.stats import rankdata
from sklearn.preprocessing import normalize


def pearson(x, y):
    if len(x) < 2:
        return np.nan
    x = np.asarray(x, dtype=float) - np.mean(x)
    y = np.asarray(y, dtype=float) - np.mean(y)
    norm = np.linalg.norm(x) * np.linalg.norm(y)
    return float(x @ y / norm) if norm else np.nan


def spearman(x, y):
    return pearson(rankdata(x), rankdata(y))


def partial_rank(x, y, covariates):
    design = np.column_stack([np.ones(len(x)), rankdata(covariates, axis=0)])
    ranks = np.column_stack([rankdata(x), rankdata(y)])
    residuals = ranks - design @ np.linalg.lstsq(design, ranks, rcond=None)[0]
    return pearson(*residuals.T)


def interval(samples):
    values = np.array(samples)
    finite = values[np.isfinite(values)]
    return [float(x) for x in np.quantile(finite, [0.025, 0.975])] if len(finite) else [None, None]


def describe(value, samples, n):
    return {
        "n": int(n), "estimate": float(value) if np.isfinite(value) else None,
        "ci95": interval(samples), "valid_bootstrap": int(np.isfinite(samples).sum()),
    }


def bootstrap_rows(data, metric, rng, draws):
    data = np.array(data)
    if not len(data):
        return describe(np.nan, [], 0)
    values = [metric(data[rng.integers(len(data), size=len(data))]) for _ in range(draws)]
    return describe(metric(data), values, len(data))


def bootstrap_clusters(groups, metric, rng, draws):
    groups = list(groups)
    values = [
        metric(np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))]))
        for _ in range(draws)
    ]
    return describe(metric(np.concatenate(groups)), values, len(groups))


def fit_rotation(early, late, centered=False):
    if centered:
        early, late = normalize(early - early.mean(axis=0)), normalize(late - late.mean(axis=0))
    return orthogonal_procrustes(early, late)[0]


def decompose_affect(affect, groups, clusters, min_per_period=5):
    """Return common-sense-standardized and overall tone differences, with coverage."""
    eligible = np.isfinite(affect)
    if not all(np.any(eligible & (groups == group)) for group in (1, 2)):
        return np.nan, np.nan, 0.0
    overall = affect[eligible & (groups == 2)].mean() - affect[eligible & (groups == 1)].mean()
    differences, weights, covered = [], [], 0
    for cluster in sorted(set(clusters) - {-1}):
        a = affect[eligible & (clusters == cluster) & (groups == 1)]
        b = affect[eligible & (clusters == cluster) & (groups == 2)]
        if min(len(a), len(b)) >= min_per_period:
            differences.append(b.mean() - a.mean())
            weights.append((len(a) + len(b)) / 2)
            covered += len(a) + len(b)
    within = np.average(differences, weights=weights) if weights else np.nan
    return float(within), float(overall), covered / eligible.sum()
