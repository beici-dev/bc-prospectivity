# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
import sys, time
import pathlib
ROOT = pathlib.Path(r"<local-path>")
(ROOT/"out").mkdir(exist_ok=True)
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

# ---------- 数据 ----------
bc = pd.read_parquet(ROOT/"data"/"litho.parquet")
bc = bc[bc.TYPE2.isin(["STRM","LAKE"])].dropna(subset=["LAT","LONG"]).reset_index(drop=True)
sd = pd.read_parquet(ROOT/"data"/"samples_dist.parquet")
bc = bc.merge(sd[["MASTERID","dist_por_km"]], on="MASTERID", how="inner")
ct = pd.read_parquet(ROOT/"data"/"catchment.parquet")
bc = bc.merge(ct[["MASTERID","downstream"]], on="MASTERID", how="left")
us = pd.read_parquet(ROOT/"data"/"us_ngs.parquet")
mf = pd.read_csv(ROOT/"data"/"minfile.csv", encoding="utf-8-sig", skipinitialspace=True, low_memory=False)
mf.columns=[c.strip() for c in mf.columns]
for c in ("DEPOSIT_TYPE_CODE1","STATUS_DESCRIPTION"): mf[c]=mf[c].astype(str).str.strip()
mrds = pd.read_csv(ROOT/"data"/"mrds"/"mrds.csv", encoding="utf-8", encoding_errors="replace",
                   low_memory=False, usecols=["latitude","longitude","country","dep_type","model"])
mrds = mrds[mrds.country.astype(str).str.strip().str.lower().isin(["united states","usa","us"])].dropna(subset=["latitude","longitude"])
mrds["dep_type"]=mrds.dep_type.astype(str).str.lower(); mrds["model"]=mrds.model.astype(str).str.lower()

# ---------- 共同元素（两套数据吻合的 12 个）----------
units = pd.read_csv(ROOT/"out"/"us_bc_units.csv")
HARM = units[(units.ratio>=0.5)&(units.ratio<=2)].elem.tolist()
bc_el = {}
for c in bc.columns:
    for suf in ("_ICP_PPM","_ICP_PCT","_ICP_PPB"):
        if c.endswith(suf): bc_el[c[:-len(suf)].upper()] = (c, suf)
us_el = {c.split("_")[0].upper(): c for c in us.columns if c.upper().endswith("_ICP40")}
HARM = [e for e in HARM if e in bc_el and e in us_el]
print(f"共同元素 {len(HARM)} 个: {', '.join(HARM)}", flush=True)

def build_bc(elems):
    out={}
    for e in elems:
        col, suf = bc_el[e]
        v = pd.to_numeric(bc[col], errors="coerce").astype(float)
        neg = v<0
        if neg.any(): v = v.where(~neg, v[neg].abs().median()/2)
        if suf=="_ICP_PPB": v = v/1000.0
        out[e]=v
    return np.log(pd.DataFrame(out).where(lambda d: d>0)).to_numpy(np.float32)

def build_us(elems):
    out={}
    for e in elems:
        v = pd.to_numeric(us[us_el[e]], errors="coerce").astype(float)
        neg = v<0
        if neg.any(): v = v.where(~neg, v[neg].abs().median()/2)
        out[e]=v
    return np.log(pd.DataFrame(out).where(lambda d: d>0)).to_numpy(np.float32)

Xbc = build_bc(HARM); Xus = build_us(HARM)
print(f"BC {Xbc.shape}  美国 {Xus.shape}", flush=True)

def hav(a1,o1,a2,o2):
    R=6371.0; p1,p2=np.radians(a1),np.radians(a2)
    x=np.sin((p2-p1)/2)**2+np.cos(p1)*np.cos(p2)*np.sin(np.radians(o2-o1)/2)**2
    return 2*R*np.arcsin(np.sqrt(x))

def mindist(la, lo, pts):
    md=np.full(len(la), np.inf)
    for a,b in zip(pts[0], pts[1]):
        np.minimum(md, hav(la,lo,a,b), out=md)
    return md

FAM = {
 "Porphyry Cu":  (("L01","L02","L03","L04"), r"porphyry"),
 "Epithermal":   (("H03","H04","H05","H08"), r"epithermal|hot spring|comstock"),
 "VMS":          (("G04","G05","G06"), r"massive sulfide|massive sulphide|volcanogenic|kuroko|besshi|cyprus"),
 "Skarn":        (("K01","K02","K03"), r"skarn|tactite"),
}

def make():
    return HistGradientBoostingClassifier(learning_rate=0.06, max_iter=200, max_leaf_nodes=31,
        min_samples_leaf=40, l2_regularization=1.0, class_weight="balanced", random_state=42)

def capture(yy, sc, frac=0.10):
    o=np.argsort(-sc); k=int(len(yy)*frac); return float(yy[o[:k]].sum()/yy.sum())

print("\n=== 六类 × 两国：迁移矩阵（统一用 12 个可比元素）===", flush=True)
print(f"  {'族':<14}{'BC矿床':>7}{'BC AUC':>9}{'BC捕获':>8}{'美矿床':>7}{'美正样':>8}{'跨国 AUC':>10}", flush=True)
rows=[]
for name,(bc_codes, us_pat) in FAM.items():
    # BC 标签：下游且 <=5km
    g = mf[mf.DEPOSIT_TYPE_CODE1.isin(bc_codes)].dropna(subset=["DECIMAL_LATITUDE","DECIMAL_LONGITUDE"])
    if len(g) < 30: continue
    md = mindist(bc.LAT.to_numpy(), bc.LONG.to_numpy(), (g.DECIMAL_LATITUDE.to_numpy(), g.DECIMAL_LONGITUDE.to_numpy()))
    dn = bc.downstream.fillna(False).to_numpy()
    pos = (md<=2) & dn; neg = (md>=10) & (~dn)
    keep = pos|neg
    y = pos[keep].astype(int)
    if y.sum() < 60: continue
    blk = (np.floor(bc.LAT.to_numpy()[keep]).astype(int).astype(str)+"_"+
           np.floor(bc.LONG.to_numpy()[keep]).astype(int).astype(str))
    Xk = Xbc[keep]
    oof=np.zeros(len(y))
    for tr,te in GroupKFold(n_splits=5).split(Xk,y,blk):
        m=make(); m.fit(Xk[tr],y[tr]); oof[te]=m.predict_proba(Xk[te])[:,1]
    auc_bc = roc_auc_score(y,oof); cap_bc = capture(y,oof)
    m_full = make(); m_full.fit(Xk, y)

    # 美国
    gu = mrds[mrds.dep_type.str.contains(us_pat, regex=True, na=False) |
              mrds.model.str.contains(us_pat, regex=True, na=False)]
    if len(gu) < 20:
        print(f"  {name:<14}{len(g):>7}{auc_bc:>9.3f}{cap_bc*100:>7.1f}%{len(gu):>7}   —— 美国样本不足", flush=True)
        rows.append({"family":name,"n_bc":len(g),"auc_bc":auc_bc,"n_us":len(gu),"auc_us":np.nan}); continue
    mdu = mindist(us.LAT.to_numpy(), us.LONG.to_numpy(), (gu.latitude.to_numpy(), gu.longitude.to_numpy()))
    upos = mdu<=10; uneg = mdu>=50
    sel = upos|uneg
    yu = upos[sel].astype(int)
    if yu.sum() < 20:
        print(f"  {name:<14}{len(g):>7}{auc_bc:>9.3f}{cap_bc*100:>7.1f}%{len(gu):>7}{int(yu.sum()):>8}   美国正样本不足", flush=True)
        rows.append({"family":name,"n_bc":len(g),"auc_bc":auc_bc,"n_us":len(gu),"n_us_pos":int(yu.sum()),"auc_us":np.nan}); continue
    sc = m_full.predict_proba(Xus[sel])[:,1]
    auc_us = roc_auc_score(yu, sc)
    print(f"  {name:<14}{len(g):>7}{auc_bc:>9.3f}{cap_bc*100:>7.1f}%{len(gu):>7}{int(yu.sum()):>8}{auc_us:>10.3f}", flush=True)
    rows.append({"family":name,"n_bc":len(g),"auc_bc":auc_bc,"cap_bc":cap_bc,
                 "n_us":len(gu),"n_us_pos":int(yu.sum()),"auc_us":auc_us})
pd.DataFrame(rows).to_csv(ROOT/"out"/"family_transfer_matrix.csv", index=False, encoding="utf-8-sig")
print("\n已存 out/family_transfer_matrix.csv", flush=True)