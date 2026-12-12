# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
"""Two figures that answer one question each: how the block size moves the number, and what adding
coordinates does to it. Both were previously drawn with two rows of dashed reference lines and
titles inside the image; both are now single panels with the reference marked once."""
import pathlib
import sys

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import figstyle
from figstyle import CAT, save

ROOT = pathlib.Path(__file__).resolve().parent.parent


def block_size():
    bc = pd.read_csv(ROOT / "out" / "sens_block.csv")
    fig, ax = figstyle.single(width=4.2, height=2.9)
    ax.plot(bc.block_deg, bc.auc, "o-", color=CAT[0], ms=4, lw=1.2, label="spatial block CV")
    ax.axhline(0.931, color=CAT[1], ls="--", lw=1.0, label="random CV (0.931)")
    # The last point sits near the axis floor; without margin its label is clipped.
    ax.set_ylim(bc.auc.min() - 0.012, 0.936)
    for i, (x, y) in enumerate(zip(bc.block_deg, bc.auc)):
        below = i < len(bc.auc) - 1
        ax.annotate(f"{0.931 - y:+.3f}", (x, y), textcoords="offset points",
                    xytext=(0, -11 if below else 9), ha="center", fontsize=6, color="0.3")
    ax.set_xlabel("block size (degrees)")
    ax.set_ylabel("AUC")
    ax.set_xticks(bc.block_deg)
    ax.legend(loc="lower left")
    save(fig, ROOT / "figures" / "block_size_curve.png")
    print("block_size_curve.png", flush=True)


def coordinate_ablation():
    """A dumbbell, not a bar chart.

    The two AUCs in each pair differ by about 0.02. Drawn as bars from zero, that difference is
    invisible; drawn as bars from a truncated axis, the bar areas misrepresent the ratio. A dumbbell
    shows the pair and the gap without inventing an area that means nothing.
    """
    d = pd.read_csv(ROOT / "out" / "california_housing.csv")
    fig, ax = figstyle.single(width=4.0, height=2.5)
    y = range(len(d))

    for i, (a, b) in enumerate(zip(d.spatial_no_coords, d.spatial_coords)):
        ax.plot([a, b], [i, i], color="0.6", lw=1.4, zorder=1)
        ax.text((a + b) / 2, i + 0.16, f"{b - a:+.3f}", ha="center", fontsize=6, color="0.3")

    ax.scatter(d.spatial_no_coords, list(y), s=34, color=CAT[0], zorder=2,
               label="six socio-economic features")
    ax.scatter(d.spatial_coords, list(y), s=34, color=CAT[1], zorder=2,
               label="plus latitude and longitude")

    ax.set_yticks(list(y))
    ax.set_yticklabels([f"{v:g} deg" for v in d.block_deg], fontsize=6.5)
    ax.set_ylabel("block size")
    ax.set_xlabel("spatial block CV AUC")
    ax.set_ylim(-0.6, len(d) - 0.3)
    # A little margin either side, so the dots are not on the frame.
    lo, hi = d[["spatial_no_coords", "spatial_coords"]].values.min(), \
              d[["spatial_no_coords", "spatial_coords"]].values.max()
    ax.set_xlim(lo - 0.004, hi + 0.004)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.40), ncol=1, handletextpad=0.3)
    save(fig, ROOT / "figures" / "coordinate_ablation.png")
    print("coordinate_ablation.png", flush=True)


if __name__ == "__main__":
    block_size()
    coordinate_ablation()