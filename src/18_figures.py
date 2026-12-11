# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
import sys
import pathlib
ROOT = pathlib.Path(r"<local-path>")
import pandas as pd, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.2))

# 左：特征重要性
imp = pd.read_csv(ROOT/"out"/"importance_5fold.csv").head(15).iloc[::-1]
elem = imp.feature.str.split("_").str[0]
ax = axes[0]
colors = ["#e4572e" if e in ("Cu","Sb","W","Mo","Au","As","Bi") else "#5fa8d3" for e in elem]
ax.barh(range(len(imp)), imp["mean"], xerr=imp["std"], color=colors, edgecolor="none", error_kw={"lw":0.8,"ecolor":"#555"})
ax.set_yticks(range(len(imp))); ax.set_yticklabels(elem, fontsize=9)
ax.set_xlabel("Permutation importance (AUC drop, 5-fold mean)")
ax.set_title("Element importance, porphyry Cu\norange = classic pathfinders", fontsize=10)
ax.grid(axis="x", alpha=0.3)

# 右：效果排序
rows = [
    ("Strict labels only\n(117 positives)", -0.184, "#9b2226"),
    ("Cross-region transfer", -0.080, "#bb3e03"),
    ("Distance thresholds", -0.092, "#9b2226"),
    ("Block size 0.5 vs 3 deg", -0.049, "#ee9b00"),
    ("Random vs spatial CV", +0.046, "#0a9396"),
    ("Geology features", +0.005, "#94d2bd"),
    ("Model choice", -0.008, "#94d2bd"),
    ("Ratio features", +0.003, "#94d2bd"),
    ("Detection limits (trees)", -0.001, "#94d2bd"),
]
rows = sorted(rows, key=lambda r: r[1])
ax = axes[1]
ax.barh(range(len(rows)), [r[1] for r in rows], color=[r[2] for r in rows], edgecolor="none")
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows], fontsize=8.5)
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("AUC change")
ax.set_title("What actually moves the number\n(blue = evaluation choices, red = task definition)", fontsize=10)
ax.grid(axis="x", alpha=0.3)

fig.suptitle("Porphyry-Cu prospectivity, British Columbia", fontsize=12)
fig.tight_layout()
fig.savefig(ROOT/"figures"/"importance_and_effects.png", dpi=170)
print("已存 figures/importance_and_effects.png", flush=True)