# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
import sys
import pathlib
ROOT = pathlib.Path(r"<local-path>")
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, GroupKFold
from sklearn.metrics import roc_auc_score

src = ROOT/"data"/"covertype"/"covtype.data.gz"
df = pd.read_csv(src, header=None, compression="gzip")
QUANT = ["Elevation","Aspect","Slope","HDist_Hydro","VDist_Hydro","HDist_Road",
         "Hillshade_9am","Hillshade_noon","Hillshade_3pm","HDist_Fire"]
df.columns = QUANT + [f"Wild_{i}" for i in range(1,5)] + [f"Soil_{i}" for i in range(1,41)] + ["Cover"]
SOIL = [f"Soil_{i}" for i in range(1,41)]
WILD = [f"Wild_{i}" for i in range(1,5)]

y = (df.Cover == 1).astype(int).to_numpy()
row = np.arange(len(df))
print(f"样本 {len(y):,}  正类 {y.sum():,} ({y.mean()*100:.1f}%)", flush=True)

CONFIGS = [
    ("quant + soil + wilderness", QUANT + SOIL + WILD, "三个都有"),
    ("quant + soil",              QUANT + SOIL,         "去掉荒野区哑变量（论文用的配置）"),
    ("quant only",                QUANT,                "再去掉 40 个土壤类型哑变量"),
]

def make():
    return HistGradientBoostingClassifier(learning_rate=0.1, max_iter=120, max_leaf_nodes=31,
        min_samples_leaf=50, l2_regularization=1.0, random_state=42)

def cv(Xm, folds):
    oof = np.zeros(len(y))
    for tr, te in folds:
        m = make(); m.fit(Xm[tr], y[tr]); oof[te] = m.predict_proba(Xm[te])[:,1]
    return roc_auc_score(y, oof)

BLOCK = 5000
blk = (row // BLOCK).astype(int)
rand_folds = list(StratifiedKFold(5, shuffle=True, random_state=0).split(row, y))
spat_folds = list(GroupKFold(n_splits=5).split(row, y, blk))

print(f"\n{'配置':<30}{'特征数':>6}{'随机CV':>9}{'空间CV':>9}{'虚高':>9}", flush=True)
rows = []
for name, cols, note in CONFIGS:
    Xm = df[cols].to_numpy(np.float32)
    r = cv(Xm, rand_folds); s = cv(Xm, spat_folds)
    print(f"{name:<30}{len(cols):>6}{r:>9.4f}{s:>9.4f}{r-s:>+9.4f}", flush=True)
    rows.append({"config": name, "note": note, "n_features": len(cols),
                 "random": r, "spatial": s, "inflation": r-s})
pd.DataFrame(rows).to_csv(ROOT/"out"/"covertype_ablation.csv", index=False, encoding="utf-8-sig")
print("\n已存 out/covertype_ablation.csv", flush=True)