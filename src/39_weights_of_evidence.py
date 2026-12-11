# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
import sys
import pathlib
ROOT = pathlib.Path(r"<local-path>")
(ROOT/"out").mkdir(exist_ok=True)
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import HistGradientBoostingClassifier

X  = pd.read_parquet(ROOT/"out"/"features2.parquet")
ct = pd.read_parquet(ROOT/"data"/"catchment.parquet")
df = pd.read_parquet(ROOT/"data"/"litho.parquet")
sd = pd.read_parquet(ROOT/"data"/"samples_dist.parquet")
s  = df.merge(sd[["MASTERID","dist_por_km"]], on="MASTERID", how="inner").merge(
        ct[["MASTERID","downstream"]], on="MASTERID", how="left")
d  = s.dist_por_km.to_numpy(); dn = s.downstream.fillna(False).to_numpy()
la, lo = s.LAT.to_numpy(), s.LONG.to_numpy()
COLS = [c for c in X.columns if not c.startswith("R_")]
Xa = X[COLS].to_numpy(dtype=np.float32)

POS = dn & (d<=5); NEG = (d>=10)&(~dn)
keep = POS|NEG
y = POS[keep].astype(int)
Xk = Xa[keep]; laK, loK = la[keep], lo[keep]
blk = (np.floor(laK).astype(int).astype(str)+"_"+np.floor(loK).astype(int).astype(str))
print(f"评估集 {len(y):,}  正 {int(y.sum()):,}  特征 {Xk.shape[1]}  块 {len(np.unique(blk))}", flush=True)

def capture(yy, sc, frac=0.10):
    o=np.argsort(-sc); k=int(len(yy)*frac); return float(yy[o[:k]].sum()/yy.sum())

# ---------- 证据权法 ----------
# 每个特征按分位数切成 N 类，对每类算 W+ = ln( P(类|有矿) / P(类|无矿) )
NBINS = 5

def wofe_fit(Xtr, ytr, nbins=NBINS):
    """返回每个特征每个分箱的权重和分箱边界"""
    model = []
    prior_pos = ytr.mean()
    for j in range(Xtr.shape[1]):
        col = Xtr[:, j]
        ok = ~np.isnan(col)
        edges = np.nanquantile(col[ok], np.linspace(0,1,nbins+1)) if ok.sum()>nbins*5 else None
        if edges is None or len(np.unique(edges)) < 3:
            model.append(None); continue
        edges = np.unique(edges); edges[0]=-np.inf; edges[-1]=np.inf
        bins = np.digitize(col, edges[1:-1])
        ws = np.zeros(len(edges)-1)
        for b in range(len(ws)):
            inb = (bins==b) & ok
            p_b_d  = (inb & (ytr==1)).sum() / max((ytr==1).sum(),1)
            p_b_nd = (inb & (ytr==0)).sum() / max((ytr==0).sum(),1)
            # 拉普拉斯平滑，避免 log(0)
            ws[b] = np.log((p_b_d+1e-6)/(p_b_nd+1e-6))
        model.append((edges, ws))
    return model

def wofe_predict(model, Xte):
    score = np.zeros(Xte.shape[0])
    for j,(m) in enumerate(model):
        if m is None: continue
        edges, ws = m
        bins = np.digitize(Xte[:, j], edges[1:-1])
        bins = np.clip(bins, 0, len(ws)-1)
        score += ws[bins]
    return score

def run_wof_eval():
    oof = np.zeros(len(y))
    for tr,te in GroupKFold(n_splits=5).split(Xk, y, blk):
        m = wofe_fit(Xk[tr], y[tr])
        oof[te] = wofe_predict(m, Xk[te])
    return oof

def run_hgb_eval():
    oof = np.zeros(len(y))
    for tr,te in GroupKFold(n_splits=5).split(Xk, y, blk):
        mm = HistGradientBoostingClassifier(learning_rate=0.06, max_iter=250, max_leaf_nodes=31,
            min_samples_leaf=40, l2_regularization=1.0, class_weight="balanced", random_state=42)
        mm.fit(Xk[tr], y[tr]); oof[te] = mm.predict_proba(Xk[te])[:,1]
    return oof

print("\n跑证据权法 ...", flush=True)
ow = run_wof_eval()
print("跑梯度提升 ...", flush=True)
oh = run_hgb_eval()

print("\n=== 经典方法 vs 机器学习（同一空间分块 CV）===", flush=True)
print(f"  {'方法':<22}{'AUC':>8}{'10%捕获':>10}", flush=True)
print(f"  {'证据权法 WofE':<22}{roc_auc_score(y,ow):>8.3f}{capture(y,ow)*100:>9.1f}%", flush=True)
print(f"  {'梯度提升 GBDT':<22}{roc_auc_score(y,oh):>8.3f}{capture(y,oh)*100:>9.1f}%", flush=True)

pd.DataFrame({"y":y,"wof_e":ow,"gbdt":oh}).to_parquet(ROOT/"out"/"wof_vs_gbdt.parquet", index=False)
print("\n已存 out/wof_vs_gbdt.parquet", flush=True)