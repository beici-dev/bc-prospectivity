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
bc = pd.read_parquet(ROOT/"data"/"litho.parquet")
bc = bc[bc.TYPE2.isin(["STRM","LAKE"])].dropna(subset=["LAT","LONG"]).reset_index(drop=True)
sd = pd.read_parquet(ROOT/"data"/"samples_dist.parquet")
bc = bc.merge(sd[["MASTERID","dist_por_km"]], on="MASTERID", how="inner")
ct = pd.read_parquet(ROOT/"data"/"catchment.parquet")
bc = bc.merge(ct[["MASTERID","downstream"]], on="MASTERID", how="left")
DN = bc.downstream.fillna(False).to_numpy()
COLS = [c for c in X.columns if not c.startswith("R_")]
Xa = X[COLS].to_numpy(np.float32)
la, lo = bc.LAT.to_numpy(), bc.LONG.to_numpy()

mf = pd.read_csv(ROOT/"data"/"minfile.csv", encoding="utf-8-sig", skipinitialspace=True, low_memory=False)
mf.columns=[c.strip() for c in mf.columns]
mf["DEPOSIT_TYPE_CODE1"]=mf.DEPOSIT_TYPE_CODE1.astype(str).str.strip()
CODES=("L01","L02","L03","L04")
g = mf[mf.DEPOSIT_TYPE_CODE1.isin(CODES)].dropna(subset=["DECIMAL_LATITUDE","DECIMAL_LONGITUDE"])

def hav_mat(la, lo, plat, plon):
    """(n,) 到 (m,) 的距离矩阵 -> (n, m) 公里"""
    a1 = np.radians(la)[:,None]; o1 = np.radians(lo)[:,None]
    a2 = np.radians(plat)[None,:]; o2 = np.radians(plon)[None,:]
    x = np.sin((a2-a1)/2)**2 + np.cos(a1)*np.cos(a2)*np.sin((o2-o1)/2)**2
    return 2*6371.0*np.arcsin(np.sqrt(np.clip(x,0,1)))

md = hav_mat(la, lo, g.DECIMAL_LATITUDE.to_numpy(), g.DECIMAL_LONGITUDE.to_numpy()).min(1)
pos = (md<=2)&DN; neg = (md>=10)&(~DN); keep = pos|neg
y = pos[keep].astype(int); Xk = Xa[keep]
lat_k, lon_k = la[keep], lo[keep]
print(f"评估集 {len(y):,}  正 {int(y.sum()):,}", flush=True)

def make():
    return HistGradientBoostingClassifier(learning_rate=0.06,max_iter=200,max_leaf_nodes=31,
        min_samples_leaf=40,l2_regularization=1.0,class_weight="balanced",random_state=42)

# 基线：普通空间分块 CV（已知 0.881）
blk = (np.floor(lat_k).astype(int).astype(str)+"_"+np.floor(lon_k).astype(int).astype(str))
oof=np.zeros(len(y))
for tr,te in GroupKFold(n_splits=5).split(Xk,y,blk):
    m=make(); m.fit(Xk[tr],y[tr]); oof[te]=m.predict_proba(Xk[te])[:,1]
print(f"空间分块 CV AUC: {roc_auc_score(y,oof):.4f}", flush=True)

# ---- SLPO ----
rng = np.random.default_rng(0)
N_POS, N_NEG = 150, 150
pi = rng.choice(np.where(y==1)[0], N_POS, replace=False)
ni = rng.choice(np.where(y==0)[0], N_NEG, replace=False)
test_idx = np.concatenate([pi, ni])
print(f"\nSLPO: {len(test_idx)} 个测试点，逐个留出（每次排除自身周围 d 内所有样本）", flush=True)

for D in (25.0, 50.0):
    preds = np.full(len(test_idx), np.nan)
    for k, ti in enumerate(test_idx):
        dd = hav_mat(lat_k[ti:ti+1], lon_k[ti:ti+1], lat_k, lon_k)[0]
        tr = dd > D
        if y[tr].sum() < 50: continue
        m = make(); m.fit(Xk[tr], y[tr])
        preds[k] = m.predict_proba(Xk[ti:ti+1])[0,1]
        if (k+1) % 50 == 0: print(f"  d={D:.0f}km: {k+1}/{len(test_idx)}", flush=True)
    ok = ~np.isnan(preds)
    yt = y[test_idx][ok]; pt = preds[ok]; it = test_idx[ok]
    pooled = roc_auc_score(yt, pt)
    # 成对 AUC：只比较距离 > D 的 (正,负) 对
    Dm = hav_mat(lat_k[it], lon_k[it], lat_k[it], lon_k[it])
    P = it[yt==1]; N = it[yt==0]
    sp = preds[ok][yt==1]; sn = preds[ok][yt==0]
    sub = Dm[np.ix_(np.where(yt==1)[0], np.where(yt==0)[0])]
    valid = sub > D
    if valid.sum() == 0:
        print(f"  无有效对", flush=True); continue
    diff = sp[:,None] - sn[None,:]
    slpo = ((diff[valid] > 0).sum() + 0.5*(diff[valid] == 0).sum()) / valid.sum()
    print(f"\n  d={D:>4.0f} km  池化 AUC {pooled:.4f}   SLPO AUC {slpo:.4f}   合并偏差 {pooled-slpo:+.4f}  (有效对 {int(valid.sum()):,})", flush=True)
    pd.DataFrame({"D": [D], "pooled_auc": [pooled], "slpo_auc": [slpo],
                  "pooling_bias": [pooled-slpo], "n_pairs": [int(valid.sum())]}).to_csv(
        ROOT/"out"/f"slpo_{int(D)}.csv", index=False, encoding="utf-8-sig")