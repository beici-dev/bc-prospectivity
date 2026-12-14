# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
"""Figure 4 (block-size curve) and Figure 5 (California coordinate ablation).

Every number is read from the result CSVs so the figure cannot drift from the
published values: random CV is the ablation row B, spatial AUC is sens_block.csv.
"""
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import figstyle
from figstyle import CAT, GOLD, INK, MUTED, label_panel, save

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _random_auc() -> float:
    ab = pd.read_csv(ROOT / "out" / "ablation.csv")
    col = ab.columns[0]
    mask = ab[col].astype(str).str.strip().str.startswith("B")
    return float(ab.loc[mask, "auc"].iloc[0])


def block_size():
    bc = pd.read_csv(ROOT / "out" / "sens_block.csv")
    random_auc = _random_auc()
    fig, ax = figstyle.single(width=4.4, height=2.9)
    ax.plot(bc.block_deg, bc.auc, "o-", color=CAT[0], ms=4.5, lw=1.4,
            mfc="white", mew=1.4, zorder=3, label="spatial block CV")
    ax.axhline(random_auc, color=CAT[1], ls=(0, (4, 2)), lw=1.0, zorder=1)
    ax.text(0.5, random_auc + 0.002, f"random CV  {random_auc:.3f}",
            color=CAT[1], fontsize=6.5, va="bottom", ha="left")
    ax.set_ylim(bc.auc.min() - 0.012, random_auc + 0.012)
    ax.set_xlim(0.35, 3.15)
    for i, (x, y) in enumerate(zip(bc.block_deg, bc.auc)):
        last = i == len(bc.auc) - 1
        ax.annotate(f"{y:.3f}\n({random_auc - y:+.3f})", (x, y), textcoords="offset points",
                    xytext=(-10, 10) if last else (0, -24), ha="right" if last else "center",
                    va="bottom" if last else "top", fontsize=6, color=INK, linespacing=1.15)
    ax.set_xlabel("block size (degrees)")
    ax.set_ylabel("AUC")
    ax.set_xticks(bc.block_deg)
    ax.legend(loc="lower left", bbox_to_anchor=(0.01, 0.04))
    save(fig, ROOT / "figures" / "block_size_curve.png")
    print("block_size_curve.png", flush=True)


def coordinate_ablation():
    d = pd.read_csv(ROOT / "out" / "california_housing.csv")
    fig, (ax1, ax2) = figstyle.double(width=7.0, height=2.8)

    # (a) spatial AUC without / with coordinates, with random-CV baselines
    y = np.arange(len(d))
    ax1.axvline(float(d.random_no_coords.iloc[0]), color=CAT[0], ls=":", lw=0.9, alpha=0.8)
    ax1.axvline(float(d.random_coords.iloc[0]), color=CAT[1], ls=":", lw=0.9, alpha=0.8)
    for i, (a, b) in enumerate(zip(d.spatial_no_coords, d.spatial_coords)):
        ax1.plot([a, b], [i, i], color="#b8bec5", lw=1.8, zorder=1, solid_capstyle="round")
        ax1.text((a + b) / 2, i + 0.15, f"{b - a:+.3f}", ha="center", fontsize=5.8, color=INK)
    ax1.scatter(d.spatial_no_coords, y, s=30, color=CAT[0], zorder=3, edgecolors="white",
                linewidths=0.6, label="six socio-economic features")
    ax1.scatter(d.spatial_coords, y, s=30, color=CAT[1], zorder=3, edgecolors="white",
                linewidths=0.6, label="plus latitude and longitude")
    ax1.set_yticks(y)
    ax1.set_yticklabels([f"{v:g}°" for v in d.block_deg])
    ax1.set_ylabel("block size")
    ax1.set_xlabel("spatial block CV AUC")
    ax1.set_ylim(-0.6, len(d) - 0.05)
    lo, hi = float(d[["spatial_no_coords", "spatial_coords"]].to_numpy().min()), \
        float(d[["spatial_no_coords", "spatial_coords", "random_no_coords", "random_coords"]].to_numpy().max())
    ax1.set_xlim(lo - 0.006, hi + 0.006)
    ax1.text(float(d.random_no_coords.iloc[0]), len(d) - 0.30, " random CV\n (no coords)",
             color=CAT[0], fontsize=5.2, ha="left", va="top")
    ax1.text(float(d.random_coords.iloc[0]), len(d) - 0.30, "random CV\n(with coords) ",
             color=CAT[1], fontsize=5.2, ha="right", va="top")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, -0.52), ncol=1,
               handletextpad=0.4, labelspacing=0.25)
    label_panel(ax1, "a")

    # (b) measured inflation, without vs with coordinates
    x = np.arange(len(d))
    w = 0.34
    ax2.bar(x - w / 2, d.gap_no_coords, w, color=CAT[0], edgecolor="none",
            label="without coordinates")
    ax2.bar(x + w / 2, d.gap_coords, w, color=CAT[1], edgecolor="none",
            label="with coordinates")
    for i, (g0, g1) in enumerate(zip(d.gap_no_coords, d.gap_coords)):
        ax2.text(i - w / 2, g0 + 0.0012, f"{g0:.3f}", ha="center", fontsize=5.6, color=INK)
        ax2.text(i + w / 2, g1 + 0.0012, f"{g1:.3f}", ha="center", fontsize=5.6, color=INK)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{v:g}°" for v in d.block_deg])
    ax2.set_xlabel("block size")
    ax2.set_ylabel("random − spatial AUC")
    ax2.set_ylim(0, float(d.gap_coords.max()) * 1.28)
    ax2.legend(loc="upper left", ncol=1, handlelength=1.1)
    label_panel(ax2, "b")

    save(fig, ROOT / "figures" / "coordinate_ablation.png")
    print("coordinate_ablation.png", flush=True)


if __name__ == "__main__":
    block_size()
    coordinate_ablation()
