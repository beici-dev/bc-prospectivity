# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
import sys
import pathlib
ROOT = pathlib.Path(r"<local-path>")
(ROOT/"out").mkdir(exist_ok=True)
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

bc = pd.read_parquet(ROOT/"data"/"litho.parquet")
bc = bc[bc.TYPE2.isin(["STRM","LAKE"])].dropna(subset=["LAT","LONG"]).reset_index(drop=True)
sd = pd.read_parquet(ROOT/"data"/"samples_dist.parquet")
bc = bc.merge(sd[["MASTERID","dist_por_km"]], on="MASTERID", how="inner")
ct = pd.read_parquet(ROOT/"data"/"catchment.parquet")
bc = bc.merge(ct[["MASTERID","downstream"]], on="MASTERID", how="left")
dn = bc.downstream.fillna(False).to_numpy()
us = pd.read_parquet(ROOT/"data"/"us_ngs.parquet")

bc_el = {}
for c in bc.columns:
    for suf in ("_ICP_PPM","_ICP_PCT","_ICP_PPB"):
        if c.endswith(suf): bc_el.setdefault(c[:-len(suf)].upper(), (c, suf))
us_el = {c.split("_")[0].upper(): c for c in us.columns if c.upper().endswith("_ICP40")}
COMMON = sorted(set(bc_el) & set(us_el))
print(f"共同元素 {len(COMMON)} 个（比 12 个多得多）", flush=True)

def logcol_bc(e):
    col, suf = bc_el[e]
    v = pd.to_numeric(bc[col], errors="coerce").astype(float)
    neg = v < 0
    if neg.any(): v = v.where(~neg, v[neg].abs().median()/2)
    if suf == "_ICP_PPB": v = v/1000.0
    return np.log(v.where(v > 0)).to_numpy(np.float64)

def logcol_us(e):
    v = pd.to_numeric(us[us_el[e]], errors="coerce").astype(float)
    neg = v < 0
    if neg.any(): v = v.where(~neg, v[neg].abs().median()/2)
    return np.log(v.where(v > 0)).to_numpy(np.float64)

def quantile_map(target, source):
    """把 target 映射到 source 的边缘分布上（按各自分位）"""
    s = source[~np.isnan(source)]
    if len(s) < 100: return target
    ss = np.sort(s)
    p = np.searchsorted(ss, target, side="left") / len(ss)
    idx = np.clip((p * (len(ss)-1)).round().astype(int), 0, len(ss)-1)
    out = ss[idx].astype(np.float64)
    out[np.isnan(target)] = np.nan
    return out

Xbc_raw = np.column_stack([logcol_bc(e) for e in COMMON]).astype(np.float32)
Xus_raw = np.column_stack([logcol_us(e) for e in COMMON]).astype(np.float32)
print(f"BC {Xbc_raw.shape}  US {Xus_raw.shape}", flush=True)

# 分位数映射：让美国每个元素的边缘分布等于 BC
print("\n分位数映射 ...", flush=True)
Xus_qm = np.column_stack([quantile_map(Xus_raw[:,j], Xbc_raw[:,j]) for j in range(len(COMMON))]).astype(np.float32)

mf = pd.read_csv(ROOT/"data"/"minfile.csv", encoding="utf-8-sig", skipinitialspace=True, low_memory=False)
mf.columns = [c.strip() for c in mf.columns]
mf["DEPOSIT_TYPE_CODE1"] = mf.DEPOSIT_TYPE_CODE1.astype(str).str.strip()
mrds = pd.read_csv(ROOT/"data"/"mrds"/"mrds.csv", encoding="utf-8", encoding_errors="replace",
                   low_memory=False, usecols=["latitude","longitude","country","dep_type","model"])
mrds = mrds[mrds.country.astype(str).str.strip().str.lower().isin(["united states","usa","us"])].dropna(subset=["latitude","longitude"])
mrds["dep_type"]=mrds.dep_type.astype(str).str.lower(); mrds["model"]=mrds.model.astype(str).str.lower()

def hav(a1,o1,a2,o2):
    R=6371.0; p1,p2=np.radians(a1),np.radians(a2)
    x=np.sin((p2-p1)/2)**2+np.cos(p1)*np.cos(p2)*np.sin(np.radians(o2-o1)/2)**2
    return 2*R*np.arcsin(np.sqrt(x))

def mindist(la, lo, pts):
    md = np.full(len(la), np.inf)
    for a,b in zip(pts[0], pts[1]):
        np.minimum(md, hav(la,lo,a,b), out=md)
    return md

FAM = {
 "Porphyry Cu": (("L01","L02","L03","L04"), r"porphyry"),
 "Epithermal":  (("H03","H04","H05","H08"), r"epithermal|hot spring|comstock"),
 "VMS":         (("G04","G05","G06"), r"massive sulfide|massive sulphide|volcanogenic|kuroko|besshi|cyprus"),
 "Skarn":       (("K01","K02","K03"), r"skarn|tactite"),
}
def make():
    return HistGradientBoostingClassifier(learning_rate=0.06,max_iter=200,max_leaf_nodes=31,
        min_samples_leaf=40,l2_regularization=1.0,class_weight="balanced",random_state=42)

print("\n=== 分位数映射 vs 12 元素比值筛选 ===", flush=True)
print(f"  {'族':<14}{'BC AUC':>9}{'旧(12元素)':>12}{'新(分位映射)':>13}{'变化':>8}", flush=True)
old = {"Porphyry Cu":0.7956,"Epithermal":0.6251,"VMS":0.5089,"Skarn":0.6130}
rows=[]
for name,(codes,pat) in FAM.items():
    g = mf[mf.DEPOSIT_TYPE_CODE1.isin(codes)].dropna(subset=["DECIMAL_LATITUDE","DECIMAL_LONGITUDE"])
    md = mindist(bc.LAT.to_numpy(), bc.LONG.to_numpy(), (g.DECIMAL_LATITUDE.to_numpy(), g.DECIMAL_LONGITUDE.to_numpy()))
    pos = (md<=2)&dn; neg = (md>=10)&(~dn); keep = pos|neg
    y = pos[keep].astype(int)
    if y.sum() < 60: continue
    Xk = Xbc_raw[keep]
    blk=(np.floor(bc.LAT.to_numpy()[keep]).astype(int).astype(str)+"_"+
         np.floor(bc.LONG.to_numpy()[keep]).astype(int).astype(str))
    oof=np.zeros(len(y))
    for tr,te in GroupKFold(n_splits=5).split(Xk,y,blk):
        m=make(); m.fit(Xk[tr],y[tr]); oof[te]=m.predict_proba(Xk[te])[:,1]
    auc_bc = roc_auc_score(y,oof)
    m_full = make(); m_full.fit(Xk,y)

    gu = mrds[mrds.dep_type.str.contains(pat, regex=True, na=False)|mrds.model.str.contains(pat, regex=True, na=False)]
    if len(gu) < 20:
        print(f"  {name:<14}{auc_bc:>9.3f}  美国矿床不足", flush=True); continue
    mdu = mindist(us.LAT.to_numpy(), us.LONG.to_numpy(), (gu.latitude.to_numpy(), gu.longitude.to_numpy()))
    upos = mdu<=10; uneg = mdu>=50; sel = upos|uneg
    yu = upos[sel].astype(int)
    if yu.sum() < 20: continue
    sc = m_full.predict_proba(Xus_qm[sel])[:,1]
    auc_new = roc_auc_score(yu, sc)
    o = old.get(name, np.nan)
    print(f"  {name:<14}{auc_bc:>9.3f}{o:>12.3f}{auc_new:>13.3f}{auc_new-o:>+8.3f}", flush=True)
    rows.append({"family":name,"auc_bc":auc_bc,"auc_old12":o,"auc_quantilemap":auc_new,"delta":auc_new-o})
pd.DataFrame(rows).to_csv(ROOT/"out"/"quantilemap_transfer.csv", index=False, encoding="utf-8-sig")
print("\n已存 out/quantilemap_transfer.csv", flush=True)