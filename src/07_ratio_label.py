# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
import io, sys, time
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
import pandas as pd, numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

import pathlib
ROOT = pathlib.Path(__file__).resolve().parent.parent
(ROOT / "out").mkdir(exist_ok=True)
(ROOT / "data").mkdir(exist_ok=True)

X  = pd.read_parquet(str(ROOT / "out" / "features2.parquet"))
df = pd.read_parquet(str(ROOT / "data" / "litho.parquet"))
sd = pd.read_parquet(str(ROOT / "data" / "samples_dist.parquet"))
s  = df.merge(sd[["MASTERID","dist_por_km"]], on="MASTERID", how="inner")
mf = pd.read_csv(str(ROOT / "data" / "minfile.csv"), encoding="utf-8-sig", skipinitialspace=True, low_memory=False)
mf.columns=[c.strip() for c in mf.columns]
for c in ("DEPOSIT_TYPE_CODE1","STATUS_DESCRIPTION"): mf[c]=mf[c].astype(str).str.strip()

EL = [c for c in X.columns if not c.startswith("R_")]
print("纯元素", len(EL), " 全部特征", X.shape[1])

def hav(la1,lo1,la2,lo2):
    R=6371.0; p1,p2=np.radians(la1),np.radians(la2)
    a=np.sin((p2-p1)/2)**2+np.cos(p1)*np.cos(p2)*np.sin(np.radians(lo2-lo1)/2)**2
    return 2*R*np.arcsin(np.sqrt(a))

def mindist(statuses, codes=("L01","L02","L03","L04")):
    g = mf[mf.DEPOSIT_TYPE_CODE1.isin(codes) & mf.STATUS_DESCRIPTION.isin(statuses)]
    g = g.dropna(subset=["DECIMAL_LATITUDE","DECIMAL_LONGITUDE"])
    la = s.LAT.to_numpy(); lo = s.LONG.to_numpy(); md = np.full(len(s), np.inf)
    for plat, plon in zip(g.DECIMAL_LATITUDE.to_numpy(), g.DECIMAL_LONGITUDE.to_numpy()):
        np.minimum(md, hav(la, lo, plat, plon), out=md)
    return md, len(g)

def make():
    return HistGradientBoostingClassifier(learning_rate=0.06, max_iter=250, max_leaf_nodes=31,
        min_samples_leaf=40, l2_regularization=1.0, class_weight="balanced", random_state=42)

def run(Xd, yd, gg):
    oof=np.zeros(len(yd))
    for tr,te in GroupKFold(n_splits=5).split(Xd,yd,gg):
        m=make(); m.fit(Xd[tr],yd[tr]); oof[te]=m.predict_proba(Xd[te])[:,1]
    auc=roc_auc_score(yd,oof); o=np.argsort(-oof); r={"auc":auc}
    for p in (0.05,0.10,0.20):
        k=int(len(yd)*p); c=yd[o[:k]].sum()/yd.sum(); r[f"cap{int(p*100)}"]=c; r[f"lift{int(p*100)}"]=c/p
    return r

rows=[]
for lab_name, sts in [("宽松(全部状态)", None),
                      ("严格(在产/曾产/勘探)", ("Producer","Past Producer","Developed Prospect"))]:
    if sts is None: md = s.dist_por_km.to_numpy(); n_occ = None
    else: md, n_occ = mindist(list(sts))
    y = np.full(len(s), -1); y[md<=2]=1; y[md>=10]=0
    msk = y>=0
    gg = (np.floor(s.LAT.to_numpy()[msk]).astype(int).astype(str)+"_"+
          np.floor(s.LONG.to_numpy()[msk]).astype(int).astype(str))
    print(f"\n[{lab_name}] 矿床数 {n_occ if n_occ else '全部'}  正 {(y[msk]==1).sum()}  负 {(y[msk]==0).sum()}  块 {len(np.unique(gg))}")
    for fname, cols in [("纯元素", EL), ("元素+比值", X.columns.tolist())]:
        Xd = X[cols].to_numpy(dtype=np.float32)[msk]
        t=time.time(); r = run(Xd, y[msk], gg)
        print(f"   {fname:<10} AUC {r['auc']:.3f}  10%捕获 {r['cap10']*100:5.1f}%  提升 {r['lift10']:.2f}×  ({time.time()-t:.0f}s, {len(cols)}特征)")
        rows.append({"标签":lab_name,"特征":fname,"特征数":len(cols), **r})
pd.DataFrame(rows).to_csv(str(ROOT / "out" / "ratio_label_matrix.csv"), index=False, encoding="utf-8-sig")
print("\n已存 ratio_label_matrix.csv")