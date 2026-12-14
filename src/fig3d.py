# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
"""Figure 6: the same gap in three unrelated fields (values synchronised to results)."""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import figstyle
from figstyle import CAT, INK, label_panel, save

ROOT = pathlib.Path(__file__).resolve().parent.parent

DATA = [
    ("Porphyry Cu\nBritish Columbia\n48,980 labelled samples", 0.922, 0.876),
    ("Forest cover\nUCI Covertype\n581,012 points", 0.940, 0.899),
    ("House value\nCalifornia census\n20,640 tracts", 0.968, 0.927),
]

fig, ax = figstyle.single(width=5.4, height=3.1)
x = np.arange(len(DATA))
w = 0.32
rand = [d[1] for d in DATA]
spat = [d[2] for d in DATA]

# Two bars per domain, with white edges so adjacent fills stay legible at print size.
ax.bar(x - w / 2, rand, w, label="random cross-validation", color=CAT[1],
       edgecolor="white", linewidth=0.6, zorder=2)
ax.bar(x + w / 2, spat, w, label="spatial block cross-validation", color=CAT[0],
       edgecolor="white", linewidth=0.6, zorder=2)

for i, (_, r, s) in enumerate(DATA):
    gap = r - s
    ax.annotate("", xy=(i + w / 2, s), xytext=(i + w / 2, r),
                arrowprops=dict(arrowstyle="<->", lw=0.75, color=INK, shrinkA=1, shrinkB=1))
    ax.text(i + w / 2 + 0.08, (r + s) / 2, f"−{gap:.3f}", va="center", ha="left",
            fontsize=7, color=INK, fontweight="bold")
    ax.text(i - w / 2, r + 0.008, f"{r:.3f}", ha="center", fontsize=6, color=INK)
    ax.text(i + w / 2, s - 0.016, f"{s:.3f}", ha="center", fontsize=6, color=INK)

ax.set_xticks(x)
ax.set_xticklabels([d[0] for d in DATA], fontsize=7)
ax.set_ylabel("AUC")
ax.set_ylim(0.84, 1.015)
ax.set_yticks(np.arange(0.84, 1.001, 0.04))
ax.margins(x=0.06)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, handlelength=1.1,
          columnspacing=1.4)

save(fig, ROOT / "figures" / "three_domains.png")
print("three_domains.png written", flush=True)
