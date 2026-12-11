# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
import sys
import pathlib
ROOT = pathlib.Path(r"<local-path>")
(ROOT/"out").mkdir(exist_ok=True)
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

X  = pd.read_parquet(ROOT/"out"/"features2.parquet")
ct = pd.read_parquet(ROOT/"data"/"catchment.parquet")
df = pd.read_parquet(ROOT/"data"/"litho.parquet")
sd = pd.read_parquet(ROOT/"data"/"samples_dist.parquet")
s  = df.merge(sd[["MASTERID","dist_por_km"]], on="MASTERID", how="inner").merge(
        ct[["MASTERID","downstream","snap_km"]], on="MASTERID", how="left")
d = s.dist_por_km.to_numpy()
dn = s.downstream.fillna(False).to_numpy()
la, lo = s.LAT.to_numpy(), s.LONG.to_numpy()
COLS = [c for c in X.columns if not c.startswith("R_")]
Xa = X[COLS].to_numpy(dtype=np.float32)
print(f"样点 {len(s):,}  下游标记 {dn.sum():,}", flush=True)

def make():
    return HistGradientBoostingClassifier(learning_rate=0.06, max_iter=200, max_leaf_nodes=31,
        min_samples_leaf=40, l2_regularization=1.0, class_weight="balanced", random_state=42)

def cv(pos, neg, tag):
    keep = pos | neg
    y = pos[keep].astype(int)
    if y.sum() < 50: print(f"  {tag}: 正样本太少"); return None
    blk = (np.floor(la[keep]).astype(int).astype(str)+"_"+np.floor(lo[keep]).astype(int).astype(str))
    if len(np.unique(blk)) < 5: print(f"  {tag}: 块太少"); return None
    oof = np.zeros(len(y))
    for tr,te in GroupKFold(n_splits=5).split(Xa[keep], y, blk):
        m=make(); m.fit(Xa[keep][tr], y[tr]); oof[te]=m.predict_proba(Xa[keep][te])[:,1]
    auc=roc_auc_score(y,oof); o=np.argsort(-oof); k=int(len(y)*0.10)
    cap=y[o[:k]].sum()/y.sum()
    print(f"  {tag:<40} 正 {int(y.sum()):5d}  AUC {auc:.3f}  10%捕获 {cap*100:5.1f}%", flush=True)
    return auc, cap

print("\n=== 标签定义对照（负样本统一：距任何斑岩类 >=10 km 且不在下游）===", flush=True)
NEG = (d >= 10) & (~dn)

cv(d<=2, NEG, "A 距离 <=2 km（现做法）")
cv(dn, NEG, "B1 仅下游（无距离限制）")
cv(dn & (d<=10), NEG, "B2 下游 且 <=10 km")
cv(dn & (d<=5),  NEG, "B3 下游 且 <=5 km")
cv(dn & (d<=3),  NEG, "B4 下游 且 <=3 km")
cv(dn & (d<=2),  NEG, "B5 下游 且 <=2 km（最严）")
cv((d<=2) | (dn & (d<=10)), NEG, "C 距离<=2 或 下游<=10 km（并集）")