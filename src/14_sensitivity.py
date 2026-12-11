# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
import sys
import pathlib
ROOT = pathlib.Path(r"<local-path>")
import pandas as pd, numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

X  = pd.read_parquet(ROOT/"out"/"features2.parquet")
sd = pd.read_parquet(ROOT/"data"/"samples_dist.parquet")
df = pd.read_parquet(ROOT/"data"/"litho.parquet")
s  = df.merge(sd[["MASTERID","dist_por_km"]], on="MASTERID", how="inner")
cols = [c for c in X.columns if not c.startswith("R_")]
Xall = X[cols].to_numpy(dtype=np.float32)
d = s.dist_por_km.to_numpy()
la, lo = s.LAT.to_numpy(), s.LONG.to_numpy()

def make(): return HistGradientBoostingClassifier(learning_rate=0.06, max_iter=200, max_leaf_nodes=31,
    min_samples_leaf=40, l2_regularization=1.0, class_weight="balanced", random_state=42)

def run(pos_km, neg_km, block_deg):
    y = np.full(len(s), -1); y[d<=pos_km]=1; y[d>=neg_km]=0
    msk = y>=0
    if y[msk].sum() < 30 or (y[msk]==0).sum() < 500: return None
    bl = (np.floor(la[msk]/block_deg).astype(int).astype(str)+"_"+
          np.floor(lo[msk]/block_deg).astype(int).astype(str))
    if len(np.unique(bl)) < 5: return None
    Xd = Xall[msk]; yd = y[msk]
    oof = np.zeros(len(yd))
    for tr,te in GroupKFold(n_splits=5).split(Xd,yd,bl):
        m=make(); m.fit(Xd[tr],yd[tr]); oof[te]=m.predict_proba(Xd[te])[:,1]
    auc=roc_auc_score(yd,oof); o=np.argsort(-oof); k=int(len(yd)*0.10)
    return dict(auc=auc, cap10=yd[o[:k]].sum()/yd.sum(), npos=int(yd.sum()), nblk=len(np.unique(bl)))

print("=== A. 空间块大小敏感性（正2km/负10km 固定）===", flush=True)
rowsA=[]
for b in (0.5, 1.0, 2.0, 3.0):
    r = run(2, 10, b)
    if r:
        print(f"  块 {b}°   AUC {r['auc']:.3f}  10%捕获 {r['cap10']*100:5.1f}%  块数 {r['nblk']}", flush=True)
        rowsA.append({"block_deg":b, **r})
pd.DataFrame(rowsA).to_csv(ROOT/"out"/"sens_block.csv", index=False, encoding="utf-8-sig")

print("\n=== B. 距离阈值敏感性（块 1° 固定）===", flush=True)
rowsB=[]
for pos, neg in [(1,5),(1,10),(2,5),(2,10),(2,20),(3,10),(3,20),(5,20),(5,30)]:
    r = run(pos, neg, 1.0)
    if r:
        print(f"  正<={pos}km 负>={neg}km   AUC {r['auc']:.3f}  10%捕获 {r['cap10']*100:5.1f}%  正样本 {r['npos']}", flush=True)
        rowsB.append({"pos_km":pos,"neg_km":neg, **r})
pd.DataFrame(rowsB).to_csv(ROOT/"out"/"sens_threshold.csv", index=False, encoding="utf-8-sig")
print("\n已存 sens_block.csv / sens_threshold.csv", flush=True)