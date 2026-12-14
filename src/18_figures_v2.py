# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
"""Figure 3: which elements carry the model (a) and which choices move the number (b)."""
import pathlib
import sys

import pandas as pd
from matplotlib.patches import Patch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import figstyle
from figstyle import CAT, GOLD, INK, MUTED, label_panel, save

ROOT = pathlib.Path(__file__).resolve().parent.parent

PATHFINDERS = {"Cu", "Mo", "Au", "Ag", "Pb", "Zn", "Sb", "As", "W", "Bi", "Te", "Re"}

imp = pd.read_csv(ROOT / "out" / "importance_5fold.csv").head(15).iloc[::-1].copy()
imp["element"] = imp["feature"].str.split("_").str[0]

fig, (ax1, ax2) = figstyle.double(width=7.2, height=3.5)

colors = [CAT[1] if e in PATHFINDERS else CAT[0] for e in imp["element"]]
ax1.barh(range(len(imp)), imp["mean"], xerr=imp["std"], color=colors, edgecolor="white",
         linewidth=0.4, error_kw={"lw": 0.6, "capsize": 1.5, "ecolor": "#4a4f55"}, zorder=2)
ax1.set_yticks(range(len(imp)))
ax1.set_yticklabels(imp["element"], fontsize=6.5)
ax1.set_xlabel("Permutation importance (AUC drop, 5-fold mean)")
ax1.set_ylim(-0.7, len(imp) - 0.3)
ax1.grid(axis="y", visible=False)
ax1.legend(handles=[Patch(facecolor=CAT[1], edgecolor="none", label="classic pathfinder"),
                    Patch(facecolor=CAT[0], edgecolor="none", label="other element")],
           loc="lower right", handlelength=1.1, borderpad=0.3)

# Values are the AUC changes quoted in the discussion: definition, validation, model/feature.
ROWS = [
    ("Strict labels only (117 pos.)", -0.205, "task definition"),
    ("Distance thresholds", -0.092, "task definition"),
    ("Block size, 0.5 vs 3°", -0.049, "validation"),
    ("Model choice", -0.008, "model / features"),
    ("Best feature engineering", +0.013, "model / features"),
    ("Split scheme (random vs spatial)", +0.046, "validation"),
]
COLOR_OF = {"task definition": CAT[1], "validation": CAT[0], "model / features": MUTED}
rows = ROWS[::-1]
y = range(len(rows))
ax2.barh(y, [r[1] for r in rows], color=[COLOR_OF[r[2]] for r in rows],
         edgecolor="white", linewidth=0.4, height=0.66, zorder=2)
ax2.axvline(0, color=INK, lw=0.7, zorder=3)
for i, (_, v, _) in enumerate(rows):
    ax2.text(v + (0.008 if v >= 0 else -0.008), i, f"{v:+.3f}".replace("-", "−"),
             va="center", ha="left" if v >= 0 else "right", fontsize=6, color=INK)
ax2.set_yticks(list(y))
ax2.set_yticklabels([r[0] for r in rows], fontsize=6.5)
ax2.set_xlabel("AUC change")
ax2.set_xlim(-0.245, 0.085)
ax2.grid(axis="y", visible=False)
ax2.legend(handles=[Patch(facecolor=COLOR_OF[k], edgecolor="none", label=k) for k in
                    ("task definition", "validation", "model / features")],
           loc="lower left", handlelength=1.1, borderpad=0.3)

label_panel(ax1, "a")
label_panel(ax2, "b")
save(fig, ROOT / "figures" / "importance_and_effects.png")
print("importance_and_effects.png written", flush=True)
