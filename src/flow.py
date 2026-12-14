# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
"""Figure 1 fallback: matplotlib schematic of the study pipeline.

The published figures/pipeline.png is rendered from figures/pipeline.archify.json with Archify
(export-svg, then PNG). This script is kept as a dependency-free fallback and writes
figures/pipeline_matplotlib.png so that running it cannot overwrite the Archify figure.
"""
import pathlib
import sys

from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import figstyle
from figstyle import CAT, GOLD, INK, MUTED

ROOT = pathlib.Path(__file__).resolve().parent.parent

fig, ax = figstyle.single(width=9.2, height=5.4)
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.axis("off")
ax.grid(False)


def box(x, y, w, h, title, lines, color, fill="white", lw=0.9, badge=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.1",
                                linewidth=lw, edgecolor=color, facecolor=fill, zorder=2))
    ax.text(x + w / 2, y + h - 1.9, title, ha="center", va="top", fontsize=7.8,
            fontweight="bold", color=color, zorder=3)
    for i, ln in enumerate(lines):
        ax.text(x + w / 2, y + h - 5.2 - i * 3.0, ln, ha="center", va="top",
                fontsize=6.2, color=INK, zorder=3)
    if badge:
        ax.scatter([x + w - 0.8], [y + h - 0.8], s=110, color=CAT[1], zorder=4)
        ax.text(x + w - 0.8, y + h - 0.8, badge, ha="center", va="center",
                fontsize=6.4, color="white", fontweight="bold", zorder=5)


def arrow(x1, y1, x2, y2, label=""):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=8,
                                 linewidth=0.8, color="#606870", zorder=1,
                                 shrinkA=1, shrinkB=1))
    if label:
        ax.text((x1 + x2) / 2 + 1.0, (y1 + y2) / 2 + 0.8, label, ha="left", va="bottom",
                fontsize=5.4, color=MUTED, style="italic")


# Column 1: data
box(1, 70, 24, 23, "Public survey data", ["BC RGS  65,008 samples", "133 analytical columns",
                                            "MINFILE  15,142 occurrences"], CAT[0], "#f2f8f9")
box(1, 42, 24, 23, "Second survey", ["USGS NGS  74,408 sites", "USGS MRDS  266,599 records",
                                      "HydroRIVERS  117,847 reaches"], CAT[0], "#f2f8f9")

# Column 2: labels and model
box(31, 70, 25, 23, "Labels", ["≤ 2 km → positive", "≥ 10 km → negative", "2–10 km discarded",
                                "alt.: downstream + ≤ 5 km"], CAT[1], "#fbf5f0")
box(31, 42, 25, 23, "Features and model", ["60 elements, log-transformed", "DL imputed at DL / 2",
                                            "HistGradientBoosting", "class-balanced"], GOLD, "#fcf8ee")

# Column 3: validation layers, each is an inflation point
box(63, 74, 35, 19, "1  Evaluation", ["random split 0.922  →  spatial block 0.876",
                                       "block size from the correlogram"], CAT[0], "#f2f8f9",
    badge="1")
box(63, 49, 35, 19, "2  Holdout", ["withhold 25 km around all 195 deposits",
                                    "top-10% capture 62.7% → 34.2%"], CAT[0], "#f2f8f9", badge="2")
box(63, 24, 35, 19, "3  Features", ["5 engineering attempts", "all within ±0.03 AUC",
                                     "one was our own leak"], CAT[0], "#f2f8f9", badge="3")

# Output
box(22, 2.5, 56, 14, "Operational output", [
    "conformal set: 16.9% of area · 68.1% of deposits · 31.2% precision",
    "91.0% empirical coverage (nominal 90%)"], "#1f2d3a", "#f4f6f8")

arrow(25, 81.5, 31, 81.5)
arrow(25, 53.5, 31, 53.5)
arrow(56, 81.5, 63, 81.5)
arrow(56, 53.5, 63, 53.5)
arrow(43.5, 70, 43.5, 65)
arrow(80.5, 74, 80.5, 68)
arrow(80.5, 49, 80.5, 43)
arrow(80.5, 24, 68, 16.5)

fig.savefig(str(ROOT / "figures" / "pipeline_matplotlib.png"))
print("pipeline_matplotlib.png written", flush=True)
