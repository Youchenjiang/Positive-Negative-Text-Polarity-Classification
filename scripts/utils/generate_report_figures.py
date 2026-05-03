#!/usr/bin/env python3
"""Generate figures used by the final assignment report."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


OUT_DIR = Path("reports/figures")


def _box(ax, xy, text, width=1.45, height=0.62, color="#EAF2F8", edge="#1F4E79", fontsize=12):
    x, y = xy
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.03,rounding_size=0.08",
        linewidth=1.35,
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
            linewidth=1.25,
            color=color,
            shrinkA=6,
            shrinkB=6,
        )
    )


def make_overall_workflow() -> None:
    fig, ax = plt.subplots(figsize=(7.2, 3.9), dpi=220)
    ax.set_xlim(0, 7.2)
    ax.set_ylim(0, 3.9)
    ax.axis("off")
    ax.set_title("Figure 1. Overall Experimental Workflow", fontsize=18, weight="bold", color="#1F4E79", pad=8)

    stages = [
        ("Data\ncheck", 0.15, 2.8, "#F3F4F6"),
        ("Sparse\nbaseline", 1.9, 2.8, "#EAF2F8"),
        ("RoBERTa\nanchor", 3.65, 2.8, "#EAF2F8"),
        ("OOF\nartifacts", 5.4, 2.8, "#DDEBFF"),
        ("DeBERTa\nbranch", 5.4, 1.6, "#E8F5E9"),
        ("Elron\nbranch", 1.9, 1.6, "#FCE7F3"),
        ("3-model\nensemble", 3.65, 0.45, "#EDE9FE"),
    ]
    for label, x, y, color in stages:
        _box(ax, (x, y), label, width=1.55, height=0.72, color=color, fontsize=15)

    _arrow(ax, (1.68, 3.16), (1.86, 3.16))
    _arrow(ax, (3.43, 3.16), (3.61, 3.16))
    _arrow(ax, (5.18, 3.16), (5.36, 3.16))
    _arrow(ax, (6.18, 2.78), (6.18, 2.35))
    _arrow(ax, (5.38, 1.96), (4.47, 1.16))
    _arrow(ax, (3.1, 1.56), (3.73, 1.12))

    ax.text(
        0.2,
        0.08,
        "Final reproduction uses saved OOF/test probability artifacts.",
        fontsize=12.5,
        color="#374151",
    )
    fig.tight_layout()
    fig.savefig(OUT_DIR / "overall_workflow.png", bbox_inches="tight")
    plt.close(fig)


def make_final_ensemble_architecture() -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=220)
    ax.set_xlim(0, 7.2)
    ax.set_ylim(0, 4.2)
    ax.axis("off")
    ax.set_title("Figure 2. Final Three-model Ensemble", fontsize=16, weight="bold", color="#1F4E79", pad=10)

    branches = [
        ("RoBERTa\nR04", 0.25, 3.0, "#EAF2F8"),
        ("DeBERTa\nbase", 0.25, 1.9, "#E8F5E9"),
        ("Elron\nsentiment", 0.25, 0.8, "#FCE7F3"),
    ]
    for label, x, y, color in branches:
        _box(ax, (x, y), label, width=1.35, color=color)

    _box(ax, (2.25, 2.55), "OOF\nprobs", width=1.25, color="#F3F4F6")
    _box(ax, (2.25, 1.25), "Test\nprobs", width=1.25, color="#F3F4F6")
    _box(ax, (4.15, 2.55), "Logistic\nstacking", width=1.45, color="#EDE9FE")
    _box(ax, (4.15, 1.25), "Soft-vote\nhedge", width=1.45, color="#FFF7E6")
    _box(ax, (6.05, 1.9), "Selected\nCSV", width=0.95, height=0.85, color="#DDEBFF", fontsize=11)

    for y in [3.31, 2.21, 1.11]:
        _arrow(ax, (1.62, y), (2.2, 2.86))
        _arrow(ax, (1.62, y), (2.2, 1.56))
    _arrow(ax, (3.52, 2.86), (4.1, 2.86))
    _arrow(ax, (3.52, 1.56), (4.1, 1.56))
    _arrow(ax, (5.62, 2.86), (6.0, 2.45))
    _arrow(ax, (5.62, 1.56), (6.0, 2.18))

    ax.text(4.15, 3.35, "Primary: 0.79796", fontsize=11, color="#374151")
    ax.text(4.15, 0.95, "Hedge: 0.79769", fontsize=11, color="#374151")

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

    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=220)
    ax.bar([i - width / 2 for i in x], public, width=width, label="Public", color="#7AA6C2")
    ax.bar([i + width / 2 for i in x], private, width=width, label="Private", color="#1F4E79")
    ax.set_title("Figure 3. Leaderboard Progression", fontsize=16, weight="bold", color="#1F4E79", pad=10)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel("Accuracy", fontsize=12)
    ax.set_ylim(0.74, 0.807)
    ax.grid(axis="y", alpha=0.22)
    ax.tick_params(axis="y", labelsize=10.5)
    ax.legend(frameon=False, loc="upper left", fontsize=11)

    for idx, val in enumerate(private):
        ax.text(idx + width / 2, val + 0.001, f"{val:.5f}", ha="center", va="bottom", fontsize=9.5, color="#111827")

    ax.annotate(
        "Third-model formalization\ncreated the main jump",
        xy=(3, 0.79796),
        xytext=(1.18, 0.7946),
        arrowprops={"arrowstyle": "->", "color": "#6B7280"},
        fontsize=10.2,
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
