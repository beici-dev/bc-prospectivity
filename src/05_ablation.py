# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
import sys, time
import pathlib
ROOT = pathlib.Path(__file__).resolve().parent.parent
(ROOT / "out").mkdir(exist_ok=True)
import pandas as pd, numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.metrics import roc_auc_score

X  = pd.read_parquet(ROOT/"out"/"features2.parquet")
sd = pd.read_parquet(ROOT/"data"/"samples_dist.parquet")
df = pd.read_parquet(ROOT/"data"/"litho.parquet")
s  = df.merge(sd[["MASTERID","dist_por_km"]], on="MASTERID", how="inner")
msk = (s.dist_por_km.to_numpy() <= 2) | (s.dist_por_km.to_numpy() >= 10)
y   = np.where(s.dist_por_km.to_numpy() <= 2, 1, 0)[msk].astype(int)
la  = s.LAT.to_numpy()[msk]; lo = s.LONG.to_numpy()[msk]
blk = (np.floor(la).astype(int).astype(str) + "_" + np.floor(lo).astype(int).astype(str))

COLS = [c for c in X.columns if not c.startswith("R_")]
Xa   = X[COLS].to_numpy(dtype=np.float32)[msk]          # log + DL/2
Xn   = s[COLS].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)[msk]  # 原值

def make():
    return HistGradientBoostingClassifier(learning_rate=0.06, max_iter=250, max_leaf_nodes=31,
        min_samples_leaf=40, l2_regularization=1.0, class_weight="balanced", random_state=42)

def run(Xd, yd, groups, spatial):
    oof = np.zeros(len(yd))
    it = (GroupKFold(n_splits=5).split(Xd, yd, groups) if spatial
          else StratifiedKFold(n_splits=5, shuffle=True, random_state=0).split(Xd, yd))
    for tr, te in it:
        m = make(); m.fit(Xd[tr], yd[tr]); oof[te] = m.predict_proba(Xd[te])[:, 1]
    auc = roc_auc_score(yd, oof); o = np.argsort(-oof); r = {"auc": auc}
    for p in (0.05, 0.10, 0.20):
        k = int(len(yd)*p); c = yd[o[:k]].sum()/yd.sum()
        r[f"cap{int(p*100)}"] = c; r[f"lift{int(p*100)}"] = c/p
    return r

rows = []
for name, Xd, sp in [("A 正确 + 空间CV", Xa, True), ("B 正确 + 随机CV", Xa, False),
                     ("C 原值 + 空间CV", Xn, True), ("D 原值 + 随机CV", Xn, False)]:
    t = time.time(); r = run(Xd, y, blk, sp)
    print(f"{name:<18} AUC {r['auc']:.3f}   10%捕获 {r['cap10']*100:5.1f}%   ({time.time()-t:.0f}s)", flush=True)
    rows.append({"配置": name, **r})

A, B, C, D = rows
print("\n=== 谁造成了虚高 ===", flush=True)
print(f"  未检出不处理（A→C）: {C['auc']-A['auc']:+.3f} AUC", flush=True)
print(f"  随机划分    （A→B）: {B['auc']-A['auc']:+.3f} AUC", flush=True)
print(f"  两者叠加    （A→D）: {D['auc']-A['auc']:+.3f} AUC", flush=True)
pd.DataFrame(rows).to_csv(ROOT/"out"/"ablation.csv", index=False, encoding="utf-8-sig")