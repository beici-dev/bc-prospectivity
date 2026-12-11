# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
import sys
import pathlib
ROOT = pathlib.Path(r"<local-path>")
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import HistGradientBoostingClassifier

X  = pd.read_parquet(ROOT/"out"/"features2.parquet")
ct = pd.read_parquet(ROOT/"data"/"catchment.parquet")
df = pd.read_parquet(ROOT/"data"/"litho.parquet")
sd = pd.read_parquet(ROOT/"data"/"samples_dist.parquet")
s  = df.merge(sd[["MASTERID","dist_por_km"]], on="MASTERID", how="inner").merge(
        ct[["MASTERID","downstream"]], on="MASTERID", how="left")
d = s.dist_por_km.to_numpy(); dn = s.downstream.fillna(False).to_numpy()
la, lo = s.LAT.to_numpy(), s.LONG.to_numpy()
COLS = [c for c in X.columns if not c.startswith("R_")]
Xa = X[COLS].to_numpy(dtype=np.float32)
POS = dn & (d<=5); NEG = (d>=10)&(~dn); keep = POS|NEG
y = POS[keep].astype(int); Xk = Xa[keep]
blk = (np.floor(la[keep]).astype(int).astype(str)+"_"+np.floor(lo[keep]).astype(int).astype(str))

def wofe_fit(Xtr, ytr, nbins=5):
    model=[]
    for j in range(Xtr.shape[1]):
        col=Xtr[:,j]; ok=~np.isnan(col)
        if ok.sum()<nbins*10: model.append(None); continue
        e=np.nanquantile(col[ok], np.linspace(0,1,nbins+1))
        if len(np.unique(e))<3: model.append(None); continue
        e=np.unique(e); e[0]=-np.inf; e[-1]=np.inf
        b=np.digitize(col, e[1:-1]); w=np.zeros(len(e)-1)
        for k in range(len(w)):
            inb=(b==k)&ok
            p1=(inb&(ytr==1)).sum()/max((ytr==1).sum(),1)
            p0=(inb&(ytr==0)).sum()/max((ytr==0).sum(),1)
            w[k]=np.log((p1+1e-6)/(p0+1e-6))
        model.append((e,w))
    return model

def wofe_pred(model, Xte):
    sc=np.zeros(Xte.shape[0])
    for j,m in enumerate(model):
        if m is None: continue
        e,w=m; b=np.clip(np.digitize(Xte[:,j], e[1:-1]),0,len(w)-1); sc+=w[b]
    return sc

def cv(splitter, tag):
    oof=np.zeros(len(y))
    for tr,te in splitter:
        m=wofe_fit(Xk[tr], y[tr]); oof[te]=wofe_pred(m, Xk[te])
    a=roc_auc_score(y,oof); o=np.argsort(-oof); k=int(len(y)*0.10)
    print(f"  {tag:<28} AUC {a:.3f}  10%捕获 {y[o[:k]].sum()/y.sum()*100:5.1f}%", flush=True)
    return a

print("=== 证据权法：随机 vs 空间 ===", flush=True)
a_rand = cv(StratifiedKFold(n_splits=5, shuffle=True, random_state=0).split(Xk, y), "WoE 随机 CV")
a_spat = cv(GroupKFold(n_splits=5).split(Xk, y, blk), "WoE 空间分块 CV")
print(f"\n  虚高 = {a_rand-a_spat:+.3f}", flush=True)

def hgb_cv(splitter, tag):
    oof=np.zeros(len(y))
    for tr,te in splitter:
        m=HistGradientBoostingClassifier(learning_rate=0.06,max_iter=200,max_leaf_nodes=31,
          min_samples_leaf=40,l2_regularization=1.0,class_weight="balanced",random_state=42)
        m.fit(Xk[tr],y[tr]); oof[te]=m.predict_proba(Xk[te])[:,1]
    a=roc_auc_score(y,oof); print(f"  {tag:<28} AUC {a:.3f}", flush=True); return a

print("\n=== 梯度提升：随机 vs 空间 ===", flush=True)
b_rand = hgb_cv(StratifiedKFold(n_splits=5, shuffle=True, random_state=0).split(Xk, y), "GBDT 随机 CV")
b_spat = hgb_cv(GroupKFold(n_splits=5).split(Xk, y, blk), "GBDT 空间分块 CV")
print(f"\n  虚高 = {b_rand-b_spat:+.3f}", flush=True)

print("\n=== 与 ProspectMap 对齐 ===", flush=True)
print(f"  {'':<24}{'随机 CV':>10}{'空间 CV':>10}{'虚高':>9}", flush=True)
print(f"  {'WoE（本项目）':<24}{a_rand:>10.3f}{a_spat:>10.3f}{a_rand-a_spat:>+9.3f}", flush=True)
print(f"  {'GBDT（本项目）':<24}{b_rand:>10.3f}{b_spat:>10.3f}{b_rand-b_spat:>+9.3f}", flush=True)
print(f"  {'WoE（ProspectMap）':<24}{0.72:>10.2f}{0.64:>10.2f}{0.087:>+9.3f}", flush=True)
print(f"  {'MLP（ProspectMap）':<24}{0.98:>10.2f}{0.95:>10.2f}{0.030:>+9.3f}", flush=True)
pd.DataFrame([{"method":"WoE","rand":a_rand,"spatial":a_spat},
              {"method":"GBDT","rand":b_rand,"spatial":b_spat}]).to_csv(
    ROOT/"out"/"wofe_inflation.csv", index=False, encoding="utf-8-sig")