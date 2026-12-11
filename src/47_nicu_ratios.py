# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
import sys
import pathlib
ROOT = pathlib.Path(r"<local-path>")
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
dn = bc.downstream.fillna(False).to_numpy()
COLS = [c for c in X.columns if not c.startswith("R_")]
Xa = X[COLS].to_numpy(np.float32)
print(f"features2: {Xa.shape}", flush=True)

mf = pd.read_csv(ROOT/"data"/"minfile.csv", encoding="utf-8-sig", skipinitialspace=True, low_memory=False)
mf.columns=[c.strip() for c in mf.columns]; mf["DEPOSIT_TYPE_CODE1"]=mf.DEPOSIT_TYPE_CODE1.astype(str).str.strip()

def hav(a1,o1,a2,o2):
    R=6371.0; p1,p2=np.radians(a1),np.radians(a2)
    x=np.sin((p2-p1)/2)**2+np.cos(p1)*np.cos(p2)*np.sin(np.radians(o2-o1)/2)**2
    return 2*R*np.arcsin(np.sqrt(x))
def mindist(la,lo,pts):
    md=np.full(len(la),np.inf)
    for a,b in zip(pts[0],pts[1]): np.minimum(md,hav(la,lo,a,b),out=md)
    return md
def make():
    return HistGradientBoostingClassifier(learning_rate=0.06,max_iter=200,max_leaf_nodes=31,
        min_samples_leaf=40,l2_regularization=1.0,class_weight="balanced",random_state=42)

# 元素列索引
def idx(sym):
    for c in COLS:
        if c.split("_")[0].upper()==sym: return COLS.index(c)
    return None
NEED = ["Cu","Ni","Cr","Mg","Fe","Zr","Co","S","Ti","Al","V","P","Mn"]
have = {s: idx(s) for s in NEED}
print("可用元素:", {k:v for k,v in have.items() if v is not None}, flush=True)

CODES = ("M01","M02","M05")
g = mf[mf.DEPOSIT_TYPE_CODE1.isin(CODES)].dropna(subset=["DECIMAL_LATITUDE","DECIMAL_LONGITUDE"])
md = mindist(bc.LAT.to_numpy(), bc.LONG.to_numpy(), (g.DECIMAL_LATITUDE.to_numpy(), g.DECIMAL_LONGITUDE.to_numpy()))
pos=(md<=2)&dn; neg=(md>=10)&(~dn); keep=pos|neg
y=pos[keep].astype(int)
print(f"\n镍铜: 正 {int(y.sum())}  负 {int((~y.astype(bool)).sum())}", flush=True)
blk=(np.floor(bc.LAT.to_numpy()[keep]).astype(int).astype(str)+"_"+
     np.floor(bc.LONG.to_numpy()[keep]).astype(int).astype(str))

def evaluate(Xm, tag):
    oof=np.zeros(len(y))
    for tr,te in GroupKFold(n_splits=5).split(Xm,y,blk):
        m=make(); m.fit(Xm[tr],y[tr]); oof[te]=m.predict_proba(Xm[te])[:,1]
    a=roc_auc_score(y,oof); o=np.argsort(-oof); k=int(len(y)*0.10)
    cap=y[o[:k]].sum()/y.sum()
    print(f"  {tag:<38} AUC {a:.3f}  10%捕获 {cap*100:5.1f}%", flush=True)
    return a

Xk = Xa[keep]
print("\n=== 镍铜：特征表达的影响 ===", flush=True)
base = evaluate(Xk, "60 元素（现有基线）")

# 镍铜专属比值
def build_ratios(pairs):
    cols=[]
    for a,b in pairs:
        ia, ib = have.get(a), have.get(b)
        if ia is None or ib is None: continue
        num = Xk[:,ia].astype(np.float64); den = Xk[:,ib].astype(np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.log(num) - np.log(den)
        r[~np.isfinite(r)] = np.nan
        cols.append(r.astype(np.float32))
    return np.column_stack(cols) if cols else None

RATIOS = [("Ni","Mg"),("Ni","Cr"),("Cu","Ni"),("Cu","Zr"),("Ni","Co"),
          ("Cu","Cr"),("Mg","Fe"),("Ni","Ti"),("Cu","Ti"),("Cr","Al")]
Rn = build_ratios(RATIOS)
print(f"  加了 {Rn.shape[1]} 个比值", flush=True)
evaluate(np.column_stack([Xk, Rn]), "60 元素 + 镍铜比值")

# 只用比值
evaluate(Rn, "只用比值")

# 比值 + 少量核心元素
keep_el = [have[s] for s in ("Cu","Ni","Cr","Mg","Fe") if have.get(s) is not None]
evaluate(np.column_stack([Xk[:,keep_el], Rn]), "5 个核心元素 + 比值")