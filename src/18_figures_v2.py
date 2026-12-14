# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
"""Two panels: which elements carry the model, and which choices move the number."""
import pathlib
import sys

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import figstyle
from figstyle import CAT, save

ROOT = pathlib.Path(__file__).resolve().parent.parent

# A pathfinder element is one a geologist would look for; the colour marks that, and the marker in
# the legend says so, instead of a subtitle baked into the image.
PATHFINDERS = {"Cu", "Mo", "Au", "Ag", "Pb", "Zn", "Sb", "As", "W", "Bi", "Te", "Re"}

imp = pd.read_csv(ROOT / "out" / "importance_5fold.csv").head(15).iloc[::-1].copy()
# Feature names carry the analytical method as a suffix ("Cu_ICP_PPM"); the element is the stem.
imp["element"] = imp["feature"].str.split("_").str[0]

fig, (ax1, ax2) = figstyle.double(width=7.0, height=3.4)

colors = [CAT[1] if e in PATHFINDERS else CAT[0] for e in imp["element"]]
ax1.barh(range(len(imp)), imp["mean"], xerr=imp["std"], color=colors, edgecolor="none",
         error_kw={"lw": 0.6, "capsize": 1.5})
ax1.set_yticks(range(len(imp)))
ax1.set_yticklabels(imp["element"], fontsize=6.5)
ax1.set_xlabel("Permutation importance (AUC drop)")

# Second panel: what moves the number, split by whether it is an evaluation choice or a definition.
ROWS = [
    ("Random vs spatial CV", 0.050, "evaluation"),
    ("Block size, 0.5 vs 3 deg", -0.049, "evaluation"),
    ("Strict labels only (117 positives)", -0.205, "definition"),
    ("Distance thresholds", -0.084, "definition"),
    ("Model choice", -0.012, "evaluation"),
    ("Ratio features", -0.003, "evaluation"),
    ("Geology features", -0.004, "evaluation"),
]
COLOR_OF = {"evaluation": CAT[0], "definition": CAT[1]}
rows = ROWS[::-1]
ax2.barh(range(len(rows)), [r[1] for r in rows], color=[COLOR_OF[r[2]] for r in rows],
         edgecolor="none")
ax2.axvline(0, color="0.2", lw=0.6)
ax2.set_yticks(range(len(rows)))
ax2.set_yticklabels([r[0] for r in rows], fontsize=6.5)
ax2.set_xlabel("AUC change")

# Explicit patches: empty barh() calls produce legend entries with the wrong colour.
from matplotlib.patches import Patch
handles = [Patch(facecolor=COLOR_OF[k], edgecolor="none", label=v) for k, v in
           (("evaluation", "evaluation choice"), ("definition", "task definition"))]
handles.append(Patch(facecolor=CAT[1], edgecolor="none", label="classic pathfinder (left)"
                     if False else "pathfinder element"))
ax1.legend(handles=[Patch(facecolor=CAT[1], edgecolor="none", label="classic pathfinder"),
                    Patch(facecolor=CAT[0], edgecolor="none", label="other element")],
           loc="lower right", handlelength=1.2)
ax2.legend(handles=handles[:2], loc="lower left", handlelength=1.2)

save(fig, ROOT / "figures" / "importance_and_effects.png")
print("importance_and_effects.png written", flush=True)