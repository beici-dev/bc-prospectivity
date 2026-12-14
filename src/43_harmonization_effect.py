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
print(f"X {X.shape}  样点 {len(bc)}", flush=True)

mf = pd.read_csv(ROOT/"data"/"minfile.csv", encoding="utf-8-sig", skipinitialspace=True, low_memory=False)
mf.columns=[c.strip() for c in mf.columns]
mf["DEPOSIT_TYPE_CODE1"]=mf.DEPOSIT_TYPE_CODE1.astype(str).str.strip()

units = pd.read_csv(ROOT/"out"/"us_bc_units.csv")
HARM = units[(units.ratio>=0.5)&(units.ratio<=2)].elem.tolist()
COLS = [c for c in X.columns if not c.startswith("R_")]
harm_cols = [c for c in COLS if c.split("_")[0].upper() in HARM]
print(f"可比元素在 features2 中的列: {len(harm_cols)} 个 → {', '.join(c.split('_')[0] for c in harm_cols)}", flush=True)
print(f"BC 全部元素列: {len(COLS)}", flush=True)

def hav(a1,o1,a2,o2):
    R=6371.0; p1,p2=np.radians(a1),np.radians(a2)
    x=np.sin((p2-p1)/2)**2+np.cos(p1)*np.cos(p2)*np.sin(np.radians(o2-o1)/2)**2
    return 2*R*np.arcsin(np.sqrt(x))

def run(codes, cols, tag):
    g = mf[mf.DEPOSIT_TYPE_CODE1.isin(codes)].dropna(subset=["DECIMAL_LATITUDE","DECIMAL_LONGITUDE"])
    md=np.full(len(bc), np.inf)
    for a,b in zip(g.DECIMAL_LATITUDE.to_numpy(), g.DECIMAL_LONGITUDE.to_numpy()):
        np.minimum(md, hav(bc.LAT.to_numpy(), bc.LONG.to_numpy(), a,b), out=md)
    pos=(md<=2)&dn; neg=(md>=10)&(~dn); keep=pos|neg
    y=pos[keep].astype(int); Xk=X[cols].to_numpy(np.float32)[keep]
    blk=(np.floor(bc.LAT.to_numpy()[keep]).astype(int).astype(str)+"_"+
         np.floor(bc.LONG.to_numpy()[keep]).astype(int).astype(str))
    oof=np.zeros(len(y))
    for tr,te in GroupKFold(n_splits=5).split(Xk,y,blk):
        m=HistGradientBoostingClassifier(learning_rate=0.06,max_iter=200,max_leaf_nodes=31,
          min_samples_leaf=40,l2_regularization=1.0,class_weight="balanced",random_state=42)
        m.fit(Xk[tr],y[tr]); oof[te]=m.predict_proba(Xk[te])[:,1]
    a=roc_auc_score(y,oof); o=np.argsort(-oof); k=int(len(y)*0.10)
    print(f"  {tag:<34} {len(cols):2d} 元素  正 {int(y.sum()):3d}   AUC {a:.3f}  10%捕获 {y[o[:k]].sum()/y.sum()*100:5.1f}%", flush=True)
    return a

print("\n=== VMS ===", flush=True)
a1=run(("G04","G05","G06"), harm_cols, "12 个跨国可比元素")
a2=run(("G04","G05","G06"), COLS, "BC 全部元素")
print(f"  全元素 - 可比子集 = {a2-a1:+.3f}", flush=True)

print("\n=== 斑岩铜 ===", flush=True)
b1=run(("L01","L02","L03","L04"), harm_cols, "12 个跨国可比元素")
b2=run(("L01","L02","L03","L04"), COLS, "BC 全部元素")
print(f"  全元素 - 可比子集 = {b2-b1:+.3f}", flush=True)

print("\n=== 浅成低温 ===", flush=True)
c1=run(("H03","H04","H05","H08"), harm_cols, "12 个跨国可比元素")
c2=run(("H03","H04","H05","H08"), COLS, "BC 全部元素")
print(f"  全元素 - 可比子集 = {c2-c1:+.3f}", flush=True)

pd.DataFrame([
    {"family": name, "n_harmonised": len(harm_cols), "auc_harmonised": h,
     "n_all": len(COLS), "auc_all": a, "cost": a - h}
    for name, h, a in [("VMS", a1, a2), ("Porphyry Cu", b1, b2), ("Epithermal", c1, c2)]
]).to_csv(ROOT/"out"/"harmonisation_effect.csv", index=False, encoding="utf-8-sig")
print("\n已存 out/harmonisation_effect.csv", flush=True)