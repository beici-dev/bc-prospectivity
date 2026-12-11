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

FAM = [("Porphyry Cu",("L01","L02","L03","L04")),("Orogenic Au",("I01","I02","I03")),
       ("VMS",("G04","G05","G06")),("Epithermal",("H04","H05","H03","H08")),
       ("Skarn",("K01","K02","K03")),("Magmatic Ni-Cu",("M01","M02","M05"))]

def run(md, use_dn, sub_bg):
    d_all = md
    if use_dn:
        pos = (d_all<=2)&dn
    else:
        pos = d_all<=2
    neg = (d_all>=10) & ((~dn) if sub_bg else True)
    keep = pos|neg
    y = pos[keep].astype(int)
    Xk = Xa[keep]
    blk=(np.floor(bc.LAT.to_numpy()[keep]).astype(int).astype(str)+"_"+
         np.floor(bc.LONG.to_numpy()[keep]).astype(int).astype(str))
    oof=np.zeros(len(y))
    for tr,te in GroupKFold(n_splits=5).split(Xk,y,blk):
        m=make(); m.fit(Xk[tr],y[tr]); oof[te]=m.predict_proba(Xk[te])[:,1]
    return roc_auc_score(y,oof), int(y.sum()), int((~y.astype(bool)).sum())

print("=== 标签定义对六类矿床的影响 ===", flush=True)
print(f"  {'族':<15}{'A 仅距离':>12}{'B +下游':>12}{'C 距离,纯背景':>14}", flush=True)
print(f"  {'':15}{'(旧论文数字)':>12}{'':>12}{'':>14}", flush=True)
rows=[]
for name, codes in FAM:
    g = mf[mf.DEPOSIT_TYPE_CODE1.isin(codes)].dropna(subset=["DECIMAL_LATITUDE","DECIMAL_LONGITUDE"])
    md = mindist(bc.LAT.to_numpy(), bc.LONG.to_numpy(), (g.DECIMAL_LATITUDE.to_numpy(), g.DECIMAL_LONGITUDE.to_numpy()))
    a,n_a,_ = run(md, False, False)
    b,n_b,_ = run(md, True, False)
    c,n_c,_ = run(md, False, True)
    print(f"  {name:<15}{a:>12.3f}{b:>12.3f}{c:>14.3f}   (n正: {n_a}/{n_b}/{n_c})", flush=True)
    rows.append({"family":name,"A_dist_only":a,"n_A":n_a,"B_dist_down":b,"n_B":n_b,"C_dist_purebg":c,"n_C":n_c})
pd.DataFrame(rows).to_csv(ROOT/"out"/"label_definition_effect.csv", index=False, encoding="utf-8-sig")
print("\nA = 距离≤2km, 负样本 = 距离≥10km（不筛背景）—— 论文现用")
print("B = 距离≤2km 且下游, 负样本 = 距离≥10km 且非下游")
print("C = 距离≤2km, 负样本 = 距离≥10km 且非下游")
print("\n已存 out/label_definition_effect.csv", flush=True)