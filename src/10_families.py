# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
import sys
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
# 标准配置：只用水系/湖泊沉积物（与项目其余部分一致）
s  = s[s.TYPE2.isin(["STRM","LAKE"])].reset_index(drop=True)
mf = pd.read_csv(str(ROOT / "data" / "minfile.csv"), encoding="utf-8-sig", skipinitialspace=True, low_memory=False)
mf.columns=[c.strip() for c in mf.columns]
for c in ("DEPOSIT_TYPE_CODE1","STATUS_DESCRIPTION"): mf[c]=mf[c].astype(str).str.strip()
STRICT=("Producer","Past Producer","Developed Prospect")
la, lo = s.LAT.to_numpy(), s.LONG.to_numpy()
# 标准配置：只用元素列，不含 26 个地质比值（R_ 前缀）
COLS = [c for c in X.columns if not c.startswith("R_")]
Xd = X[COLS].to_numpy(dtype=np.float32)

def hav(a1,o1,a2,o2):
    R=6371.0; p1,p2=np.radians(a1),np.radians(a2)
    x=np.sin((p2-p1)/2)**2+np.cos(p1)*np.cos(p2)*np.sin(np.radians(o2-o1)/2)**2
    return 2*R*np.arcsin(np.sqrt(x))

def md_of(g):
    md=np.full(len(s), np.inf)
    for a,b in zip(g.DECIMAL_LATITUDE.to_numpy(), g.DECIMAL_LONGITUDE.to_numpy()):
        np.minimum(md, hav(la,lo,a,b), out=md)
    return md

def make(): return HistGradientBoostingClassifier(learning_rate=0.06, max_iter=200, max_leaf_nodes=31,
    min_samples_leaf=40, l2_regularization=1.0, class_weight="balanced", random_state=42)

FAM = [
 ("Porphyry Cu",       ("L01","L02","L03","L04")),
 ("Orogenic Au",       ("I01","I02","I03")),
 ("VMS",               ("G04","G05","G06")),
 ("Epithermal Au-Ag",  ("H04","H05","H03","H08")),
 ("Skarn",             ("K01","K02","K03")),
 ("Magmatic Ni-Cu-PGE",("M01","M02","M05")),
]
rows=[]
for name, codes in FAM:
    g = mf[mf.DEPOSIT_TYPE_CODE1.isin(codes)].dropna(subset=["DECIMAL_LATITUDE","DECIMAL_LONGITUDE"])
    if len(g) < 30:
        print(f"{name}: 矿床太少 ({len(g)}), 跳过", flush=True); continue
    gs = g[g.STATUS_DESCRIPTION.isin(STRICT)]
    d_all = md_of(g); d_str = md_of(gs) if len(gs) else np.full(len(s), np.inf)
    y = np.full(len(s), -1); y[d_all<=2]=1; y[d_all>=10]=0
    msk = y>=0
    gg = (np.floor(la[msk]).astype(int).astype(str)+"_"+np.floor(lo[msk]).astype(int).astype(str))
    pos_idx = np.where(msk)[0]
    oof = np.full(len(s), np.nan)
    for tr,te in GroupKFold(n_splits=5).split(Xd[msk], y[msk], gg):
        m=make(); m.fit(Xd[msk][tr], y[msk][tr]); oof[pos_idx[te]] = m.predict_proba(Xd[msk][te])[:,1]
    ya = y[msk]; oa = oof[msk]
    auc = roc_auc_score(ya, oa); o=np.argsort(-oa); k=int(len(ya)*0.10)
    cap = ya[o[:k]].sum()/ya.sum()
    sp = (d_str<=2); bg = (d_all>=10); sel = sp|bg
    auc_strict = roc_auc_score(sp[sel].astype(int), oof[sel]) if sp.sum()>5 else float("nan")
    print(f"{name:<20} 矿床 {len(g):4d} 严格 {len(gs):3d} 正 {int(ya.sum()):5d}  AUC {auc:.3f}  10%捕获 {cap*100:5.1f}%  严格子集AUC {auc_strict:.3f}", flush=True)
    rows.append({"family":name,"codes":",".join(codes),"n_occ":len(g),"n_strict":len(gs),
                 "n_pos":int(ya.sum()),"auc":auc,"cap10":cap,"auc_strict":auc_strict})
pd.DataFrame(rows).to_csv(str(ROOT / "out" / "deposit_families.csv"), index=False, encoding="utf-8-sig")
print("\n已存 deposit_families.csv", flush=True)