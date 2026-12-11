# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
import sys, time
import pathlib
ROOT = pathlib.Path(__file__).resolve().parent.parent
(ROOT / "out").mkdir(exist_ok=True)
import pandas as pd, numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

X  = pd.read_parquet(ROOT/"out"/"features2.parquet")
sd = pd.read_parquet(ROOT/"data"/"samples_dist.parquet")
df = pd.read_parquet(ROOT/"data"/"litho.parquet")
s  = df.merge(sd[["MASTERID","dist_por_km"]], on="MASTERID", how="inner")
msk = (s.dist_por_km.to_numpy() <= 2) | (s.dist_por_km.to_numpy() >= 10)
y = np.where(s.dist_por_km.to_numpy() <= 2, 1, 0)[msk].astype(int)
blk = (np.floor(s.LAT.to_numpy()[msk]).astype(int).astype(str) + "_" +
       np.floor(s.LONG.to_numpy()[msk]).astype(int).astype(str))
COLS = [c for c in X.columns if not c.startswith("R_")]
Xa = X[COLS].to_numpy(dtype=np.float32)[msk]

def make():
    return HistGradientBoostingClassifier(learning_rate=0.06, max_iter=200, max_leaf_nodes=31,
        min_samples_leaf=40, l2_regularization=1.0, class_weight="balanced", random_state=42)

pos_idx = np.where(y == 1)[0]; neg_idx = np.where(y == 0)[0]
rng = np.random.default_rng(0)

print("=== 学习曲线：正样本数量 vs 性能 ===", flush=True)
print("（负样本固定，5 折空间分块 CV，每次重复 3 遍取均值）", flush=True)
rows = []
for n_pos in (60, 120, 240, 480, 900, 1397):
    if n_pos > len(pos_idx): continue
    aucs = []
    for rep in range(3):
        keep_pos = rng.choice(pos_idx, size=n_pos, replace=False)
        keep = np.concatenate([keep_pos, neg_idx]); keep.sort()
        Xs, ys, bs = Xa[keep], y[keep], blk[keep]
        if len(np.unique(bs)) < 5: continue
        oof = np.zeros(len(ys))
        for tr, te in GroupKFold(n_splits=5).split(Xs, ys, bs):
            if ys[tr].sum() < 10: return_ = None
            m = make(); m.fit(Xs[tr], ys[tr]); oof[te] = m.predict_proba(Xs[te])[:,1]
        aucs.append(roc_auc_score(ys, oof))
    if aucs:
        print(f"  正样本 {n_pos:5d}   AUC {np.mean(aucs):.3f} ± {np.std(aucs):.3f}", flush=True)
        rows.append({"n_pos": n_pos, "auc": float(np.mean(aucs)), "std": float(np.std(aucs))})
pd.DataFrame(rows).to_csv(ROOT/"out"/"learning_curve.csv", index=False, encoding="utf-8-sig")
print("\n已存 learning_curve.csv", flush=True)