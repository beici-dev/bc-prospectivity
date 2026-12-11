# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
import sys
import pathlib
ROOT = pathlib.Path(r"<local-path>")
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

X = pd.read_parquet(ROOT/"out"/"features2.parquet")
df = pd.read_parquet(ROOT/"data"/"litho.parquet")
sd = pd.read_parquet(ROOT/"data"/"samples_dist.parquet")
mf = pd.read_csv(ROOT/"data"/"minfile.csv", encoding="utf-8-sig", skipinitialspace=True, low_memory=False)
mf.columns=[c.strip() for c in mf.columns]
mf["DEPOSIT_TYPE_CODE1"]=mf.DEPOSIT_TYPE_CODE1.astype(str).str.strip()

def hav(a1,o1,a2,o2):
    R=6371.0; p1,p2=np.radians(a1),np.radians(a2)
    x=np.sin((p2-p1)/2)**2+np.cos(p1)*np.cos(p2)*np.sin(np.radians(o2-o1)/2)**2
    return 2*R*np.arcsin(np.sqrt(x))
def make():
    return HistGradientBoostingClassifier(learning_rate=0.06,max_iter=200,max_leaf_nodes=31,
        min_samples_leaf=40,l2_regularization=1.0,class_weight="balanced",random_state=42)

def run(codes, all_types, all_feats):
    s = df.merge(sd[["MASTERID","dist_por_km"]], on="MASTERID", how="inner")
    if not all_types:
        s = s[s.TYPE2.isin(["STRM","LAKE"])]
    s = s.reset_index(drop=True)
    Xd = X.to_numpy(np.float32) if all_feats else X[[c for c in X.columns if not c.startswith("R_")]].to_numpy(np.float32)
    la, lo = s.LAT.to_numpy(), s.LONG.to_numpy()
    g = mf[mf.DEPOSIT_TYPE_CODE1.isin(codes)].dropna(subset=["DECIMAL_LATITUDE","DECIMAL_LONGITUDE"])
    md = np.full(len(s), np.inf)
    for a,b in zip(g.DECIMAL_LATITUDE.to_numpy(), g.DECIMAL_LONGITUDE.to_numpy()):
        np.minimum(md, hav(la,lo,a,b), out=md)
    y = np.full(len(s), -1); y[md<=2]=1; y[md>=10]=0
    msk = y>=0
    blk = (np.floor(la[msk]).astype(int).astype(str)+"_"+np.floor(lo[msk]).astype(int).astype(str))
    oof=np.zeros(msk.sum())
    for tr,te in GroupKFold(n_splits=5).split(Xd[msk], y[msk], blk):
        m=make(); m.fit(Xd[msk][tr], y[msk][tr]); oof[te]=m.predict_proba(Xd[msk][te])[:,1]
    return roc_auc_score(y[msk], oof), int((y[msk]==1).sum()), Xd.shape[1], int(msk.sum())

FAM = [("Porphyry Cu",("L01","L02","L03","L04")),("VMS",("G04","G05","G06")),
       ("Epithermal",("H04","H05","H03","H08")),("Skarn",("K01","K02","K03")),
       ("Magmatic Ni-Cu",("M01","M02","M05"))]
print("=== 配置的影响 ===", flush=True)
print(f"  {'族':<15}{'86列/全类型':>13}{'86列/水系':>12}{'60列/全类型':>13}{'60列/水系':>12}", flush=True)
print(f"  {'':15}{'(论文)':>13}{'':>12}{'':>13}{'(标准)':>12}", flush=True)
rows=[]
for name,codes in FAM:
    a,_,_,_ = run(codes, True, True)
    b,n_b,f_b,ns_b = run(codes, False, True)
    c,_,_,_ = run(codes, True, False)
    d,n_d,f_d,ns_d = run(codes, False, False)
    print(f"  {name:<15}{a:>13.3f}{b:>12.3f}{c:>13.3f}{d:>12.3f}", flush=True)
    rows.append({"family":name,"f86_all":a,"f86_strm":b,"f60_all":c,"f60_strm":d,
                 "n_pos_std":n_d,"n_samples_std":ns_d})
pd.DataFrame(rows).to_csv(ROOT/"out"/"config_effect.csv", index=False, encoding="utf-8-sig")
print(f"\n  标准配置样本数: 镍铜 {rows[-1]['n_pos_std']} 正 / {rows[-1]['n_samples_std']} 总", flush=True)
print("已存 out/config_effect.csv", flush=True)