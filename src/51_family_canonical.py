# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
import sys
import pathlib
ROOT = pathlib.Path(r"<local-path>")
(ROOT/"out").mkdir(exist_ok=True)
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score

# ============ 唯一真相源：标签与特征定义集中在这里 ============
X  = pd.read_parquet(ROOT/"out"/"features2.parquet")
bc = pd.read_parquet(ROOT/"data"/"litho.parquet")
bc = bc[bc.TYPE2.isin(["STRM","LAKE"])].dropna(subset=["LAT","LONG"]).reset_index(drop=True)
sd = pd.read_parquet(ROOT/"data"/"samples_dist.parquet")
bc = bc.merge(sd[["MASTERID","dist_por_km"]], on="MASTERID", how="inner")
ct = pd.read_parquet(ROOT/"data"/"catchment.parquet")
bc = bc.merge(ct[["MASTERID","downstream"]], on="MASTERID", how="left")

COLS = [c for c in X.columns if not c.startswith("R_")]   # 60 元素
Xa = X[COLS].to_numpy(np.float32)
la, lo = bc.LAT.to_numpy(), bc.LONG.to_numpy()
DN = bc.downstream.fillna(False).to_numpy()
POS_KM, NEG_KM = 2.0, 10.0
print(f"样点 {len(bc):,}  特征 {len(COLS)}  正阈值 {POS_KM} km  负阈值 {NEG_KM} km", flush=True)

mf = pd.read_csv(ROOT/"data"/"minfile.csv", encoding="utf-8-sig", skipinitialspace=True, low_memory=False)
mf.columns=[c.strip() for c in mf.columns]
for c in ("DEPOSIT_TYPE_CODE1","STATUS_DESCRIPTION"): mf[c]=mf[c].astype(str).str.strip()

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

def labels(md, use_dn):
    pos = (md<=POS_KM) & (DN if use_dn else True)
    neg = (md>=NEG_KM) & ((~DN) if use_dn else True)
    return pos, neg

def run_family(codes, use_dn, B=400, seed=7):
    g = mf[mf.DEPOSIT_TYPE_CODE1.isin(codes)].dropna(subset=["DECIMAL_LATITUDE","DECIMAL_LONGITUDE"])
    md = mindist((g.DECIMAL_LATITUDE.to_numpy(), g.DECIMAL_LONGITUDE.to_numpy()))
    pos, neg = labels(md, use_dn); keep = pos|neg
    y = pos[keep].astype(int); Xk = Xa[keep]
    blk = (np.floor(la[keep]).astype(int).astype(str)+"_"+np.floor(lo[keep]).astype(int).astype(str))
    if y.sum() < 30 or (1-y).sum() < 100: return None
    oof=np.zeros(len(y))
    for tr,te in GroupKFold(n_splits=5).split(Xk,y,blk):
        m=make(); m.fit(Xk[tr],y[tr]); oof[te]=m.predict_proba(Xk[te])[:,1]
    rng=np.random.default_rng(seed); ub=np.unique(blk); au=[]; ap=[]
    for _ in range(B):
        pick=rng.choice(ub, size=len(ub), replace=True)
        idx=np.concatenate([np.where(blk==b)[0] for b in pick])
        yy=y[idx]
        if yy.sum()<5 or (~yy.astype(bool)).sum()<5: continue
        au.append(roc_auc_score(yy,oof[idx])); ap.append(average_precision_score(yy,oof[idx]))
    a=roc_auc_score(y,oof)
    o=np.argsort(-oof); k=int(len(y)*0.10)
    return {"auc":a,"lo":np.percentile(au,2.5),"hi":np.percentile(au,97.5),
            "pr":average_precision_score(y,oof),"pr_lo":np.percentile(ap,2.5),"pr_hi":np.percentile(ap,97.5),
            "p10":float(y[o[:k]].mean()),"base":float(y.mean()),
            "n_pos":int(y.sum()),"n":int(len(y)),"n_blocks":int(len(ub))}

FAM = [("Porphyry Cu",("L01","L02","L03","L04")),("Orogenic Au",("I01","I02","I03")),
       ("VMS",("G04","G05","G06")),("Epithermal Au-Ag",("H04","H05","H03","H08")),
       ("Skarn",("K01","K02","K03")),("Magmatic Ni-Cu-PGE",("M01","M02","M05"))]

rows=[]
for defn,use_dn,tag in [("A_dist_only",False,"仅距离"),("B_dist_and_downstream",True,"距离+下游")]:
    print(f"\n=== 定义 {tag} ===", flush=True)
    print(f"  {'族':<20}{'正样本':>7}{'AUC':>7}{'95% CI':>17}{'PR-AUC':>8}{'P@10%':>7}{'基线':>7}", flush=True)
    for name,codes in FAM:
        r = run_family(codes, use_dn)
        if r is None: 
            print(f"  {name:<20}   样本不足", flush=True); continue
        print(f"  {name:<20}{r['n_pos']:>7}{r['auc']:>7.3f}  [{r['lo']:.3f},{r['hi']:.3f}]{r['pr']:>8.3f}{r['p10']*100:>6.1f}%{r['base']*100:>6.1f}%", flush=True)
        rows.append({"definition":defn,"family":name,**r})
pd.DataFrame(rows).to_csv(ROOT/"out"/"family_canonical.csv", index=False, encoding="utf-8-sig")
print("\n已存 out/family_canonical.csv（唯一真相源，两个定义都给）", flush=True)