"""Render research figures from aggregate JSON without access to the corpora."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

STATIC = "#245782"
CONTEXT = "#148071"
AFFECT = "#a35331"

METHODS = {
    "released": "Released SGNS",
    "procrustes_2000": "Procrustes · 2,000 frequent",
    "procrustes_6000": "Procrustes · 6,000 frequent",
    "procrustes_centered_6000": "Centered Procrustes · 6,000",
    "procrustes_midfreq_2000": "Procrustes · 2,000 mid-frequency",
    "neighbor_turnover": "Nearest-neighbour turnover",
    "tfidf_contrast": "Word TF-IDF",
    "pooled_sgns_contrast": "Mean SGNS context",
    "minilm_contrast": "MiniLM context",
    "social_abs": "SocialSent · absolute change",
    "axis_abs": "Seed axis · absolute change",
    "ridge_abs": "Ridge valence · absolute change",
    "context_valence_overall_abs": "Context valence · overall",
    "context_valence_within_abs": "Context valence · common senses",
    "frequency_turnover": "Absolute log frequency change",
}


def finish(fig, directory, name):
    fig.savefig(directory / name, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def forest(ax, records, labels, groups, xlabel, guide=0):
    for y, (record, group) in enumerate(zip(records, groups)):
        value = record["estimate"]
        if value is None:
            continue
        lower, upper = record["ci95"]
        if lower is not None:
            ax.plot([lower, upper], [y, y], color=group, lw=2)
        ax.scatter(value, y, color=group, s=30, zorder=4)
        ax.text(0.985, y, f'n={record["n"]}', transform=ax.get_yaxis_transform(),
                ha="right", va="center", color="#465464", fontsize=8)
    ax.axvline(guide, color="#84919d", lw=1, ls="--", zorder=0)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - .5, -.5)
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", alpha=.15)


def make_figures(data, output):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
        "axes.spines.left": False, "axes.labelcolor": "#263743", "text.color": "#152939",
        "xtick.color": "#465464", "ytick.color": "#263743", "ytick.major.size": 0,
    })
    output.mkdir(parents=True, exist_ok=True)
    main = data["dwug_windows"]["1850_1990"]
    keys = list(METHODS)
    colors = [STATIC] * 6 + [CONTEXT] * 3 + [AFFECT] * 5 + ["#647380"]
    fig, ax = plt.subplots(figsize=(10, 7.2), layout="constrained")
    records = [main["graded_benchmark"][key] for key in keys]
    forest(ax, records, [METHODS[key] for key in keys], colors,
           "Spearman ρ with DWUG graded change (95% intervals)")
    ax.set_xlim(-.75, 1.0)
    ax.set_title("How each measure tracks DWUG English sense change", loc="left", fontweight="bold", pad=12)
    finish(fig, output, "dwug_benchmark.png")

    validation = data["affective_validation"]["comparison"]
    specs = [
        ("axis_1830_level", "Seed axis · matched 1830s"),
        ("ridge_1830_level", "Ridge valence · matched 1830s"),
        ("social_1850_for_1830_level", "SocialSent 1850s vs HistEmo 1830s"),
        ("modern_norm_for_1830_level_baseline", "Modern human ratings vs HistEmo"),
        ("axis_1850_to_2000_vs_cross_panel_change", "Seed axis · change"),
        ("ridge_1850_to_2000_vs_cross_panel_change", "Ridge valence · change"),
        ("social_1850_to_2000_vs_cross_panel_change", "SocialSent · change"),
    ]
    fig, ax = plt.subplots(figsize=(10, 4.8), layout="constrained")
    forest(ax, [validation[key] for key, _ in specs], [label for _, label in specs],
           [STATIC] * 4 + [AFFECT] * 3, "Spearman ρ with human ratings")
    ax.axhline(3.5, color="#d6dde4", lw=1)
    ax.set_xlim(-.7, 1.0)
    ax.set_title("Valence levels and changes pose different tests", loc="left", fontweight="bold")
    ax.text(.02, 3.5, "Change compares historical experts with modern raters",
            transform=ax.get_yaxis_transform(), fontsize=8, va="center", backgroundcolor="white")
    finish(fig, output, "affective_validation.png")

    scores = data["gwsd"]["oed"]["methods"]
    labels = ["Word TF-IDF", "Character TF-IDF", "Mean SGNS context", "MiniLM context"]
    keys = ["word_tfidf", "char_tfidf", "pooled_sgns", "minilm"]
    fig, axes = plt.subplots(1, 2, figsize=(11.3, 3.1), layout="constrained")
    for ax, key, title, xlabel, guide, limits in (
        (axes[0], "human_spearman_cluster_bootstrap", "All rated OED pairs", "Spearman ρ (n = lemma clusters)", 0, (-.03, .57)),
        (axes[1], "within_usage_ordering", "Competing definitions for the same OED use",
         "Mean ordering accuracy (n = lemmas)", .5, (.35, .95)),
    ):
        forest(ax, [scores[method][key] for method in keys], labels, [CONTEXT] * 4, xlabel, guide)
        ax.set_xlim(*limits)
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
    fig.suptitle("GWSD genuine OED usages", x=.07, ha="left", fontweight="bold")
    finish(fig, output, "gwsd_oed.png")

    focus = ["procrustes_6000", "tfidf_contrast", "minilm_contrast", "social_abs", "axis_abs", "ridge_abs",
             "context_valence_overall_abs", "context_valence_within_abs"]
    short = ["SGNS drift", "TF-IDF", "MiniLM", "SocialSent", "Seed axis", "Ridge valence",
             "Context tone", "Within-sense tone"]
    matrix = np.full((len(focus), len(focus)), np.nan)
    counts = np.zeros_like(matrix, dtype=int)
    for row, first in enumerate(focus):
        for col, second in enumerate(focus[:row]):
            agreement = main["method_agreement"]
            record = agreement.get(f"{first}__{second}") or agreement[f"{second}__{first}"]
            if record["estimate"] is not None:
                matrix[row, col] = record["estimate"]
                counts[row, col] = record["n"]
    fig, ax = plt.subplots(figsize=(9.6, 6.3), layout="constrained")
    img = ax.imshow(matrix, vmin=-1, vmax=1, cmap="RdBu", interpolation="none")
    for row, col in zip(*np.where(np.isfinite(matrix))):
        value = matrix[row, col]
        ax.text(col, row, f"{value if abs(value) >= .005 else 0:.2f}\n({counts[row, col]})", ha="center", va="center",
                color="white" if abs(value) > .64 else "#152939", fontsize=9)
    ax.set_xticks(range(len(short)), short, rotation=27, ha="right")
    ax.set_yticks(range(len(short)), short)
    ax.set_title("Agreement between unsigned historical change measures", loc="left", fontweight="bold")
    ax.set_xlabel("Spearman ρ, with the number of shared targets in parentheses")
    fig.colorbar(img, ax=ax, shrink=.75, label="Spearman ρ")
    finish(fig, output, "method_agreement.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, default=Path("historical/results/metrics.json"))
    parser.add_argument("--output", type=Path, default=Path("historical/results"))
    args = parser.parse_args()
    make_figures(json.loads(args.metrics.read_text(encoding="utf-8")), args.output)


if __name__ == "__main__":
    main()
