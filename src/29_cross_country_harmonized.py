# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
import sys
import pathlib
ROOT = pathlib.Path(r"<local-path>")
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

us = pd.read_parquet(ROOT/"data"/"us_ngs.parquet")
bc = pd.read_parquet(ROOT/"data"/"litho.parquet")
bc = bc[bc.TYPE2.isin(["STRM","LAKE"])].dropna(subset=["LAT","LONG"]).reset_index(drop=True)
sd = pd.read_parquet(ROOT/"data"/"samples_dist.parquet")
bc = bc.merge(sd[["MASTERID","dist_por_km"]], on="MASTERID", how="inner")
units = pd.read_csv(ROOT/"out"/"us_bc_units.csv")

# 只用两套数据中位数倍差在 0.5–2 之间的元素
harm = units[(units.ratio>=0.5)&(units.ratio<=2)].elem.tolist()
print(f"两套数据吻合的元素 {len(harm)} 个: {', '.join(harm)}", flush=True)

us_el = {c.split("_")[0].upper(): c for c in us.columns if c.upper().endswith("_ICP40")}
bc_el = {}
for c in bc.columns:
    for suf in ("_ICP_PPM","_ICP_PCT","_ICP_PPB"):
        if c.endswith(suf): bc_el[c[:-len(suf)].upper()] = (c, suf)

def build(df, el_map, is_bc, elems):
    out={}
    for e in elems:
        if is_bc:
            col, suf = el_map[e]
            v = pd.to_numeric(df[col], errors="coerce").astype(float)
            neg = v<0
            if neg.any(): v = v.where(~neg, v[neg].abs().median()/2)
            if suf=="_ICP_PPB": v = v/1000.0
        else:
            v = pd.to_numeric(df[el_map[e]], errors="coerce").astype(float)
            neg = v<0
            if neg.any(): v = v.where(~neg, v[neg].abs().median()/2)
        out[e]=v
    return np.log(pd.DataFrame(out).where(lambda d: d>0))

dus = pd.read_csv(ROOT/"out"/"us_porphyry_cu.csv")
def hav(a1,o1,a2,o2):
    R=6371.0; p1,p2=np.radians(a1),np.radians(a2)
    x=np.sin((p2-p1)/2)**2+np.cos(p1)*np.cos(p2)*np.sin(np.radians(o2-o1)/2)**2
    return 2*R*np.arcsin(np.sqrt(x))
md = np.full(len(us), np.inf)
for a,b in zip(dus.latitude.to_numpy(), dus.longitude.to_numpy()):
    np.minimum(md, hav(us.LAT.to_numpy(), us.LONG.to_numpy(), a, b), out=md)
pos = md<=10; neg = md>=50; sel = pos|neg
yv = pos[sel].astype(int)

msk = (bc.dist_por_km.to_numpy()<=2)|(bc.dist_por_km.to_numpy()>=10)
ybc = np.where(bc.dist_por_km.to_numpy()<=2,1,0)[msk]

def run(elems, tag):
    Xb = build(bc, bc_el, True, elems).to_numpy(np.float32)[msk]
    Xu = build(us, us_el, False, elems).to_numpy(np.float32)[sel]
    m = HistGradientBoostingClassifier(learning_rate=0.06, max_iter=200, max_leaf_nodes=31,
        min_samples_leaf=40, l2_regularization=1.0, class_weight="balanced", random_state=42)
    m.fit(Xb, ybc)
    auc = roc_auc_score(yv, m.predict_proba(Xu)[:,1])
    print(f"  {tag:<34} {len(elems):2d} 元素   AUC {auc:.3f}", flush=True)
    return auc

print("\n=== 跨国迁移：元素子集对照 ===", flush=True)
all_e = sorted(set(us_el)&set(bc_el))
a = run(all_e, "全部共有元素")
b = run(harm, "只保留两套数据吻合的元素")
print(f"\n  吻合子集相对全集: {b-a:+.3f} AUC", flush=True)
print(f"  对照：BC 同区域空间 CV = 0.876", flush=True)