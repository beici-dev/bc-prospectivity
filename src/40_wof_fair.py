# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
import sys
import pathlib
ROOT = pathlib.Path(r"<local-path>")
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
POS = dn & (d<=5); NEG = (d>=10)&(~dn); keep = POS|NEG
y = POS[keep].astype(int); Xk = Xa[keep]
laK, loK = la[keep], lo[keep]
blk = (np.floor(laK).astype(int).astype(str)+"_"+np.floor(loK).astype(int).astype(str))

def capture(yy, sc, frac=0.10):
    o=np.argsort(-sc); k=int(len(yy)*frac); return float(yy[o[:k]].sum()/yy.sum())

def wofe_fit(Xtr, ytr, nbins=5):
    model=[]
    for j in range(Xtr.shape[1]):
        col=Xtr[:,j]; ok=~np.isnan(col)
        if ok.sum()<nbins*10: model.append(None); continue
        edges=np.nanquantile(col[ok], np.linspace(0,1,nbins+1))
        if len(np.unique(edges))<3: model.append(None); continue
        edges=np.unique(edges); edges[0]=-np.inf; edges[-1]=np.inf
        bins=np.digitize(col, edges[1:-1]); ws=np.zeros(len(edges)-1)
        for b in range(len(ws)):
            inb=(bins==b)&ok
            p1=(inb&(ytr==1)).sum()/max((ytr==1).sum(),1)
            p0=(inb&(ytr==0)).sum()/max((ytr==0).sum(),1)
            ws[b]=np.log((p1+1e-6)/(p0+1e-6))
        model.append((edges,ws))
    return model

def wofe_predict(model,Xte):
    sc=np.zeros(Xte.shape[0])
    for j,m in enumerate(model):
        if m is None: continue
        edges,ws=m; b=np.clip(np.digitize(Xte[:,j],edges[1:-1]),0,len(ws)-1); sc+=ws[b]
    return sc

def cv_wof(idx):
    oof=np.zeros(len(y))
    for tr,te in GroupKFold(n_splits=5).split(Xk,y,blk):
        m=wofe_fit(Xk[tr][:,idx], y[tr]); oof[te]=wofe_predict(m, Xk[te][:,idx])
    return oof

def cv_hgb(idx):
    oof=np.zeros(len(y))
    for tr,te in GroupKFold(n_splits=5).split(Xk,y,blk):
        mm=HistGradientBoostingClassifier(learning_rate=0.06,max_iter=250,max_leaf_nodes=31,
            min_samples_leaf=40,l2_regularization=1.0,class_weight="balanced",random_state=42)
        mm.fit(Xk[tr][:,idx],y[tr]); oof[te]=mm.predict_proba(Xk[te][:,idx])[:,1]
    return oof

# 地质上不冗余的 8 个层（斑岩铜典型指示元素，彼此相关性较低）
SMALL = ["Cu_ICP_PPM","Mo_ICP_PPM","Ba_ICP_PPM","Sr_ICP_PPM","K_ICP_PCT","P_ICP_PCT","Zn_AAS_PPM","As_ICP_PPM"]
idx_small = [COLS.index(c) for c in SMALL if c in COLS]
print(f"小子集 {len(idx_small)} 层: {', '.join(COLS[i] for i in idx_small)}", flush=True)

# 检查这 8 层的相关性
sub = pd.DataFrame(Xk[:,idx_small], columns=[COLS[i] for i in idx_small])
cc = sub.corr().abs()
off = cc.where(~np.eye(len(cc),dtype=bool)).stack()
print(f"子集内平均 |相关| = {off.mean():.3f}   最大 = {off.max():.3f}", flush=True)
allc = pd.DataFrame(Xk, columns=COLS).corr().abs()
allo = allc.where(~np.eye(len(allc),dtype=bool)).stack()
print(f"全 60 层平均 |相关| = {allo.mean():.3f}", flush=True)

print("\n=== WofE vs GBDT：特征数的影响 ===", flush=True)
print(f"  {'配置':<28}{'WofE AUC':>11}{'GBDT AUC':>11}", flush=True)
rows=[]
for name, idx in [("全 60 层", list(range(len(COLS)))), (f"精选 {len(idx_small)} 层", idx_small)]:
    ow=cv_wof(idx); oh=cv_hgb(idx)
    aw, ah = roc_auc_score(y,ow), roc_auc_score(y,oh)
    print(f"  {name:<28}{aw:>11.3f}{ah:>11.3f}", flush=True)
    print(f"  {'  └ 10% 捕获':<28}{capture(y,ow)*100:>10.1f}%{capture(y,oh)*100:>10.1f}%", flush=True)
    rows.append({"features":name,"n":len(idx),"wof_auc":aw,"gbdt_auc":ah})
pd.DataFrame(rows).to_csv(ROOT/"out"/"wof_vs_gbdt.csv", index=False, encoding="utf-8-sig")
print("\n已存 out/wof_vs_gbdt.csv", flush=True)