#!/usr/bin/env python3
"""Generate figures used by the final assignment report."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


OUT_DIR = Path("reports/figures")


def _box(ax, xy, text, width=2.25, height=0.78, color="#EAF2F8", edge="#1F4E79", fontsize=9):
    x, y = xy
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.03,rounding_size=0.08",
        linewidth=1.25,
        edgecolor=edge,
        facecolor=color,
    )
    ax.add_patch(patch)
    ax.text(x + width / 2, y + height / 2, text, ha="center", va="center", fontsize=fontsize, color="#111827")
    return patch


def _arrow(ax, start, end, color="#4B5563"):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=14,
            linewidth=1.1,
            color=color,
            shrinkA=6,
            shrinkB=6,
        )
    )


def make_overall_workflow() -> None:
    fig, ax = plt.subplots(figsize=(12, 5.2), dpi=180)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5.2)
    ax.axis("off")
    ax.set_title("Figure 1. Overall Experimental Workflow", fontsize=15, weight="bold", color="#1F4E79", pad=12)

    stages = [
        ("Dataset\nValidation", 0.4, 3.6, "#F3F4F6"),
        ("Sparse\nBaselines", 3.0, 3.6, "#EAF2F8"),
        ("RoBERTa\nAnchor", 5.6, 3.6, "#EAF2F8"),
        ("K-fold OOF\nArtifacts", 8.2, 3.6, "#DDEBFF"),
        ("Elron Sentiment\nThird Branch", 3.0, 1.9, "#FCE7F3"),
        ("Two-model\nDiagnosis", 5.6, 1.9, "#FFF7E6"),
        ("DeBERTa\nSecond Branch", 8.2, 1.9, "#E8F5E9"),
        ("3-model\nEnsemble", 5.6, 0.35, "#EDE9FE"),
    ]
    for label, x, y, color in stages:
        _box(ax, (x, y), label, color=color)

    _arrow(ax, (2.65, 4.0), (2.95, 4.0))
    _arrow(ax, (5.25, 4.0), (5.55, 4.0))
    _arrow(ax, (7.85, 4.0), (8.15, 4.0))
    _arrow(ax, (9.3, 3.55), (9.3, 2.75))
    _arrow(ax, (8.15, 2.3), (7.85, 2.3))
    _arrow(ax, (5.55, 2.3), (5.25, 2.3))
    _arrow(ax, (4.1, 1.85), (5.95, 1.1))
    _arrow(ax, (6.7, 1.85), (6.7, 1.15))
    _arrow(ax, (9.1, 1.85), (7.45, 1.05))

    ax.text(
        0.45,
        0.15,
        "Each stage answers a question exposed by the previous stage; final reproduction uses the saved OOF/test probability artifacts.",
        fontsize=8.8,
        color="#374151",
    )
    fig.tight_layout()
    fig.savefig(OUT_DIR / "overall_workflow.png", bbox_inches="tight")
    plt.close(fig)


def make_final_ensemble_architecture() -> None:
    fig, ax = plt.subplots(figsize=(12, 5.0), dpi=180)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5)
    ax.axis("off")
    ax.set_title("Figure 2. Final Three-model Ensemble Architecture", fontsize=15, weight="bold", color="#1F4E79", pad=12)

    branches = [
        ("RoBERTa R04\n5-fold probs", 0.6, 3.5, "#EAF2F8"),
        ("DeBERTa-base\n5-fold probs", 0.6, 2.2, "#E8F5E9"),
        ("Elron sentiment\n5-fold probs", 0.6, 0.9, "#FCE7F3"),
    ]
    for label, x, y, color in branches:
        _box(ax, (x, y), label, width=2.2, color=color)

    _box(ax, (4.1, 3.05), "OOF positive-class\nprobabilities", width=2.45, color="#F3F4F6")
    _box(ax, (4.1, 1.2), "Aligned test\nprobabilities", width=2.45, color="#F3F4F6")
    _box(ax, (7.35, 3.05), "Logistic Regression\nOOF stacking", width=2.55, color="#EDE9FE")
    _box(ax, (7.35, 1.2), "Fixed-weight\nsoft-vote hedge", width=2.55, color="#FFF7E6")
    _box(ax, (10.4, 2.15), "Final selected\nKaggle submissions", width=1.25, height=1.05, color="#DDEBFF", fontsize=8.2)

    for y in [3.9, 2.6, 1.3]:
        _arrow(ax, (2.85, y), (4.05, 3.45))
        _arrow(ax, (2.85, y), (4.05, 1.6))
    _arrow(ax, (6.6, 3.45), (7.3, 3.45))
    _arrow(ax, (6.6, 1.6), (7.3, 1.6))
    _arrow(ax, (9.95, 3.45), (10.35, 2.85))
    _arrow(ax, (9.95, 1.6), (10.35, 2.45))

    ax.text(7.35, 4.22, "Primary: private 0.79796", fontsize=8.8, color="#374151")
    ax.text(7.35, 0.82, "Hedge: private 0.79769", fontsize=8.8, color="#374151")

    fig.tight_layout()
    fig.savefig(OUT_DIR / "final_ensemble_architecture.png", bbox_inches="tight")
    plt.close(fig)


def make_leaderboard_progression() -> None:
    candidates = [
        ("RoBERTa\nanchor", 0.75647, 0.76648),
        ("2-model\nstacking", 0.75564, 0.76824),
        ("3-model\nsoft-vote", 0.77548, 0.78819),
        ("3-model\nstacking", 0.78925, 0.79796),
        ("Final\nsoft-vote", 0.78760, 0.79769),
    ]
    labels = [c[0] for c in candidates]
    public = [c[1] for c in candidates]
    private = [c[2] for c in candidates]
    x = list(range(len(candidates)))
    width = 0.36

    fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=180)
    ax.bar([i - width / 2 for i in x], public, width=width, label="Public", color="#7AA6C2")
    ax.bar([i + width / 2 for i in x], private, width=width, label="Private", color="#1F4E79")
    ax.set_title("Figure 3. Leaderboard Progression of Main Candidates", fontsize=15, weight="bold", color="#1F4E79", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.74, 0.807)
    ax.grid(axis="y", alpha=0.22)
    ax.legend(frameon=False, loc="upper left")

    for idx, val in enumerate(private):
        ax.text(idx + width / 2, val + 0.001, f"{val:.5f}", ha="center", va="bottom", fontsize=7.8, color="#111827")

    ax.annotate(
        "Third-model formalization creates\nthe main route-level jump",
        xy=(3, 0.79796),
        xytext=(1.55, 0.8038),
        arrowprops={"arrowstyle": "->", "color": "#6B7280"},
        fontsize=8.5,
        color="#374151",
    )
    fig.tight_layout()
    fig.savefig(OUT_DIR / "leaderboard_progression.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    make_overall_workflow()
    make_final_ensemble_architecture()
    make_leaderboard_progression()
    for path in sorted(OUT_DIR.glob("*.png")):
        print(path)


if __name__ == "__main__":
    main()
