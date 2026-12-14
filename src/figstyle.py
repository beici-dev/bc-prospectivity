# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
"""One place for figure styling.

Every figure in this repository imports this module. Two reasons, and the second is the real one:
a paper whose figures disagree about type size looks assembled from parts, and a colour ramp
chosen per figure is a colour ramp that is not perceptually ordered in at least one of them.

SciencePlots supplies the type and line-weight proportions of a journal page. 'no-latex' because
its default style sets text.usetex, and LaTeX is not a dependency here. Crameri's maps supply the
colour: they are perceptually uniform and monotone in lightness, so they stay ordered for a
colour-vision-deficient reader and in greyscale print.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scienceplots  # noqa: F401  registers the 'science' styles used below
import cmcrameri.cm as cmc  # noqa: F401  registers the colour maps

# Applied on import so a caller cannot forget it.
plt.style.use(["science", "no-latex"])
plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 400,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.linewidth": 0.6,
    "axes.edgecolor": "#2b2f33",
    "axes.titlesize": 0,          # titles belong in the caption, not in the image
    "axes.labelsize": 8,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.minor.width": 0.35,
    "ytick.minor.width": 0.35,
    "axes.grid": True,
    "grid.color": "#d9dde1",
    "grid.linewidth": 0.35,
    "grid.alpha": 0.7,
    "legend.frameon": False,
    "legend.fontsize": 6.5,
    "xtick.direction": "out",
    "ytick.direction": "out",
})

# Sequential, for a quantity that only increases.
SEQ = cmc.batlow
# Diverging, for a signed quantity centred on zero.
DIV = cmc.vik
# Two-series categorical, distinguishable in greyscale.
CAT = ["#0a6b7c", "#b8561a"]
GOLD = "#c9962e"
INK = "#2b2f33"
MUTED = "#8a939c"


def label_panel(ax, text, x=-0.12, y=1.04):
    """Lower-case panel label outside the plotting area, journal style."""
    ax.text(x, y, text, transform=ax.transAxes, fontsize=9, fontweight="bold",
            va="bottom", ha="left", color=INK)


def single(width=3.4, height=2.6):
    """A one-column figure, close to a journal's column width."""
    return plt.subplots(figsize=(width, height))


def double(width=6.9, height=2.7):
    """A two-column figure, for a pair of panels."""
    return plt.subplots(1, 2, figsize=(width, height))


def save(fig, path):
    fig.tight_layout()
    fig.savefig(str(path))
    plt.close(fig)
    return path