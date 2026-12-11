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
    return HistGradientBoostingClassifier(learning_rate=0.06, max_iter=250, max_leaf_nodes=31,
        min_samples_leaf=40, l2_regularization=1.0, class_weight="balanced", random_state=42)

# OOF 预测
t0=time.time()
oof = np.zeros(len(y))
for tr, te in GroupKFold(n_splits=5).split(Xa, y, blk):
    m = make(); m.fit(Xa[tr], y[tr]); oof[te] = m.predict_proba(Xa[te])[:,1]
print(f"OOF 完成 {time.time()-t0:.0f}s", flush=True)

def stats(yy, ss):
    auc = roc_auc_score(yy, ss); o = np.argsort(-ss); k = int(len(yy)*0.10)
    return auc, yy[o[:k]].sum()/yy.sum()

auc0, cap0 = stats(y, oof)
print(f"点估计: AUC {auc0:.3f}   10%捕获 {cap0*100:.1f}%", flush=True)

# 按空间块 bootstrap（块内样本相关，必须整块重采样）
rng = np.random.default_rng(42)
uniq = np.unique(blk)
idx_by_blk = {b: np.where(blk == b)[0] for b in uniq}
aucs, caps = [], []
for i in range(1000):
    pick = rng.choice(uniq, size=len(uniq), replace=True)
    idx = np.concatenate([idx_by_blk[b] for b in pick])
    yy = y[idx]; ss = oof[idx]
    if yy.sum() < 10 or yy.sum() == len(yy): continue
    a, c = stats(yy, ss); aucs.append(a); caps.append(c)

aucs = np.array(aucs); caps = np.array(caps)
print(f"\n=== 按空间块 bootstrap（{len(aucs)} 次重采样）===", flush=True)
print(f"  AUC       {auc0:.3f}   95% CI [{np.percentile(aucs,2.5):.3f}, {np.percentile(aucs,97.5):.3f}]", flush=True)
print(f"  10%捕获   {cap0*100:.1f}%   95% CI [{np.percentile(caps,2.5)*100:.1f}%, {np.percentile(caps,97.5)*100:.1f}%]", flush=True)
pd.DataFrame([{"metric":"auc","point":auc0,"lo":np.percentile(aucs,2.5),"hi":np.percentile(aucs,97.5)},
              {"metric":"cap10","point":cap0,"lo":np.percentile(caps,2.5),"hi":np.percentile(caps,97.5)}]
             ).to_csv(ROOT/"out"/"bootstrap_ci.csv", index=False, encoding="utf-8-sig")
print("\n已存 bootstrap_ci.csv", flush=True)