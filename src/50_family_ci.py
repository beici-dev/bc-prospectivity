# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
import sys
import pathlib
ROOT = pathlib.Path(r"<local-path>")
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score

X  = pd.read_parquet(ROOT/"out"/"features2.parquet")
bc = pd.read_parquet(ROOT/"data"/"litho.parquet")
bc = bc[bc.TYPE2.isin(["STRM","LAKE"])].dropna(subset=["LAT","LONG"]).reset_index(drop=True)
sd = pd.read_parquet(ROOT/"data"/"samples_dist.parquet")
bc = bc.merge(sd[["MASTERID","dist_por_km"]], on="MASTERID", how="inner")
ct = pd.read_parquet(ROOT/"data"/"catchment.parquet")
bc = bc.merge(ct[["MASTERID","downstream"]], on="MASTERID", how="left")
dn = bc.downstream.fillna(False).to_numpy()
COLS = [c for c in X.columns if not c.startswith("R_")]
Xa = X[COLS].to_numpy(np.float32)
la, lo = bc.LAT.to_numpy(), bc.LONG.to_numpy()

mf = pd.read_csv(ROOT/"data"/"minfile.csv", encoding="utf-8-sig", skipinitialspace=True, low_memory=False)
mf.columns=[c.strip() for c in mf.columns]
mf["DEPOSIT_TYPE_CODE1"]=mf.DEPOSIT_TYPE_CODE1.astype(str).str.strip()
mf["STATUS_DESCRIPTION"]=mf.STATUS_DESCRIPTION.astype(str).str.strip()
STRICT=("Producer","Past Producer","Developed Prospect")

def hav(a1,o1,a2,o2):
    R=6371.0; p1,p2=np.radians(a1),np.radians(a2)
    x=np.sin((p2-p1)/2)**2+np.cos(p1)*np.cos(p2)*np.sin(np.radians(o2-o1)/2)**2
    return 2*R*np.arcsin(np.sqrt(x))
def mindist(pts):
    md=np.full(len(bc), np.inf)
    for a,b in zip(pts[0],pts[1]): np.minimum(md,hav(la,lo,a,b),out=md)
    return md
def make():
    return HistGradientBoostingClassifier(learning_rate=0.06,max_iter=200,max_leaf_nodes=31,
        min_samples_leaf=40,l2_regularization=1.0,class_weight="balanced",random_state=42)

FAM = [("Porphyry Cu",("L01","L02","L03","L04")),("Orogenic Au",("I01","I02","I03")),
       ("VMS",("G04","G05","G06")),("Epithermal",("H04","H05","H03","H08")),
       ("Skarn",("K01","K02","K03")),("Magmatic Ni-Cu",("M01","M02","M05"))]

def boot_ci(y, s, blocks, B=500, seed=7):
    """按空间块重采样的 bootstrap"""
    rng=np.random.default_rng(seed)
    ub=np.unique(blocks); out_auc=[]; out_ap=[]
    for _ in range(B):
        pick=rng.choice(ub, size=len(ub), replace=True)
        idx=np.concatenate([np.where(blocks==b)[0] for b in pick])
        yy=y[idx]
        if yy.sum()<5 or (~yy.astype(bool)).sum()<5: continue
        out_auc.append(roc_auc_score(yy, s[idx]))
        out_ap.append(average_precision_score(yy, s[idx]))
    return (np.percentile(out_auc,[2.5,97.5]), np.percentile(out_ap,[2.5,97.5]))

print("=== 六族：AUC / PR-AUC / 精确率@10% + 块 bootstrap 95% CI ===", flush=True)
print(f"  {'族':<15}{'AUC':>7}{'95% CI':>16}{'PR-AUC':>8}{'95% CI':>16}{'P@10%':>8}{'基线':>7}", flush=True)
rows=[]
for name,codes in FAM:
    g = mf[mf.DEPOSIT_TYPE_CODE1.isin(codes)].dropna(subset=["DECIMAL_LATITUDE","DECIMAL_LONGITUDE"])
    md = mindist((g.DECIMAL_LATITUDE.to_numpy(), g.DECIMAL_LONGITUDE.to_numpy()))
    pos=(md<=2)&dn; neg=(md>=10)&(~dn); keep=pos|neg
    y=pos[keep].astype(int); Xk=Xa[keep]
    bl=(np.floor(la[keep]).astype(int).astype(str)+"_"+np.floor(lo[keep]).astype(int).astype(str))
    oof=np.zeros(len(y))
    for tr,te in GroupKFold(n_splits=5).split(Xk,y,bl):
        m=make(); m.fit(Xk[tr],y[tr]); oof[te]=m.predict_proba(Xk[te])[:,1]
    auc=roc_auc_score(y,oof); ap=average_precision_score(y,oof)
    (alo,ahi),(plo,phi)=boot_ci(y,oof,bl)
    o=np.argsort(-oof); k=int(len(y)*0.10); p10=y[o[:k]].mean()
    base=y.mean()
    print(f"  {name:<15}{auc:>7.3f}  [{alo:.3f},{ahi:.3f}]{ap:>8.3f}  [{plo:.3f},{phi:.3f}]{p10*100:>7.1f}%{base*100:>6.1f}%", flush=True)
    rows.append({"family":name,"auc":auc,"auc_lo":alo,"auc_hi":ahi,"pr_auc":ap,"ap_lo":plo,"ap_hi":phi,
                 "precision_at_10":p10,"base_rate":base,"n_pos":int(y.sum())})
pd.DataFrame(rows).to_csv(ROOT/"out"/"family_ci.csv", index=False, encoding="utf-8-sig")
print("\n已存 out/family_ci.csv", flush=True)