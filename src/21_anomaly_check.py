# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
import sys
import pathlib
ROOT = pathlib.Path(__file__).resolve().parent.parent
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
Xr  = X[COLS].to_numpy(dtype=np.float32)[msk]
Xan = np.load(ROOT/"out"/"anomaly.npy")
Xc  = np.hstack([Xr, Xan])

def make():
    return HistGradientBoostingClassifier(learning_rate=0.06, max_iter=200, max_leaf_nodes=31,
        min_samples_leaf=40, l2_regularization=1.0, class_weight="balanced", random_state=42)

def oof_of(Xd):
    o = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=5).split(Xd, y, blk):
        m = make(); m.fit(Xd[tr], y[tr]); o[te] = m.predict_proba(Xd[te])[:,1]
    return o

def boot(o, n=600):
    rng = np.random.default_rng(7); uniq = np.unique(blk)
    ib = {b: np.where(blk==b)[0] for b in uniq}; out=[]
    for _ in range(n):
        pk = rng.choice(uniq, size=len(uniq), replace=True)
        i = np.concatenate([ib[b] for b in pk])
        if y[i].sum() < 10 or y[i].sum()==len(i): continue
        out.append(roc_auc_score(y[i], o[i]))
    return np.array(out)

print("跑 OOF ...", flush=True)
oa = oof_of(Xr); oc = oof_of(Xc)
print(f"  绝对含量      AUC {roc_auc_score(y,oa):.3f}", flush=True)
print(f"  合并异常特征  AUC {roc_auc_score(y,oc):.3f}", flush=True)

ba, bc = boot(oa), boot(oc)
print(f"\n=== Bootstrap 95% CI ===", flush=True)
print(f"  绝对含量    [{np.percentile(ba,2.5):.3f}, {np.percentile(ba,97.5):.3f}]", flush=True)
print(f"  合并异常    [{np.percentile(bc,2.5):.3f}, {np.percentile(bc,97.5):.3f}]", flush=True)
d = np.percentile(bc,2.5) - np.percentile(ba,97.5)
print(f"\n  两个区间的间隙: {d:+.4f}  ({'不重叠，提升显著' if d>0 else '有重叠，提升不显著'})", flush=True)
np.save(ROOT/"out"/"oof_combined.npy", oc)