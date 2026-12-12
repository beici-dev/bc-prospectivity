# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
"""The same gap in three unrelated fields.

Values are the measured AUCs from 05_ablation.py on the geochemical survey and from the Covertype
and California runs; the gap column is their difference.
"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import figstyle
from figstyle import CAT, save

ROOT = pathlib.Path(__file__).resolve().parent.parent

DATA = [
    ("Porphyry Cu\nBritish Columbia\n60,479 samples", 0.931, 0.881, "+0.050"),
    ("Forest cover\nUCI Covertype\n581,012 points", 0.940, 0.899, "+0.041"),
    ("House value\nCalifornia census\n20,640 tracts", 0.968, 0.927, "+0.041"),
]

fig, ax = figstyle.single(width=4.8, height=3.0)
x = np.arange(len(DATA))
w = 0.34
random_auc = [d[1] for d in DATA]
spatial_auc = [d[2] for d in DATA]

ax.bar(x - w / 2, random_auc, w, label="random cross-validation", color=CAT[1])
ax.bar(x + w / 2, spatial_auc, w, label="spatial block cross-validation", color=CAT[0])

for i, (_, r, s, gap) in enumerate(DATA):
    # Only the gap is labelled. The absolute AUCs are in the table; repeating them beside the bars
    # put a number on top of the arrow and made both unreadable.
    ax.annotate("", xy=(i + w / 2, s), xytext=(i + w / 2, r),
                arrowprops=dict(arrowstyle="<->", lw=0.7, color="0.3"))
    ax.text(i + w / 2 + 0.06, (r + s) / 2, gap, va="center", ha="left", fontsize=6.5, color=CAT[1])

ax.set_xticks(x)
ax.set_xticklabels([d[0] for d in DATA], fontsize=6.5)
ax.set_ylabel("AUC")
ax.set_ylim(0.82, 1.00)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, handlelength=1.4)

save(fig, ROOT / "figures" / "three_domains.png")
print("three_domains.png written", flush=True)