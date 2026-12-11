# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
import sys
import pathlib
ROOT = pathlib.Path(r"<local-path>")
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

units = pd.read_csv(ROOT/"out"/"us_bc_units.csv")
HARM = set(units[(units.ratio>=0.5)&(units.ratio<=2)].elem.str.upper())
bc_el={}
for c in bc.columns:
    for suf in ("_ICP_PPM","_ICP_PCT","_ICP_PPB"):
        if c.endswith(suf): bc_el.setdefault(c[:-len(suf)].upper(),(c,suf))
us_el={c.split("_")[0].upper():c for c in us.columns if c.upper().endswith("_ICP40")}
USE = sorted(HARM & set(bc_el) & set(us_el))
print(f"用 12 元素：{', '.join(USE)}", flush=True)

def build_bc():
    out={}
    for e in USE:
        col,suf = bc_el[e]
        v = pd.to_numeric(bc[col],errors="coerce").astype(float)
        neg=v<0
        if neg.any(): v=v.where(~neg, v[neg].abs().median()/2)
        if suf=="_ICP_PPB": v=v/1000.0
        out[e]=v
    return np.log(pd.DataFrame(out).where(lambda d:d>0)).to_numpy(np.float32)
def build_us():
    out={}
    for e in USE:
        v = pd.to_numeric(us[us_el[e]],errors="coerce").astype(float)
        neg=v<0
        if neg.any(): v=v.where(~neg, v[neg].abs().median()/2)
        out[e]=v
    return np.log(pd.DataFrame(out).where(lambda d:d>0)).to_numpy(np.float32)
Xbc, Xus = build_bc(), build_us()

mf = pd.read_csv(ROOT/"data"/"minfile.csv", encoding="utf-8-sig", skipinitialspace=True, low_memory=False)
mf.columns=[c.strip() for c in mf.columns]; mf["DEPOSIT_TYPE_CODE1"]=mf.DEPOSIT_TYPE_CODE1.astype(str).str.strip()
mrds = pd.read_csv(ROOT/"data"/"mrds"/"mrds.csv", encoding="utf-8", encoding_errors="replace",
                   low_memory=False, usecols=["latitude","longitude","country","dep_type","model"])
mrds = mrds[mrds.country.astype(str).str.strip().str.lower().isin(["united states","usa","us"])].dropna(subset=["latitude","longitude"])
mrds["dep_type"]=mrds.dep_type.astype(str).str.lower(); mrds["model"]=mrds.model.astype(str).str.lower()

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

FAM = {"Porphyry Cu":(("L01","L02","L03","L04"), r"porphyry"),
       "Epithermal":(("H03","H04","H05","H08"), r"epithermal|hot spring|comstock"),
       "Skarn":(("K01","K02","K03"), r"skarn|tactite")}

print("\n=== 少量本地标签能救回来吗 ===", flush=True)
print(f"  {'族':<13}{'BC训练':>9}{'+0%美国':>10}{'+10%':>8}{'+25%':>8}{'+50%':>8}", flush=True)
rows=[]
for name,(codes,pat) in FAM.items():
    g = mf[mf.DEPOSIT_TYPE_CODE1.isin(codes)].dropna(subset=["DECIMAL_LATITUDE","DECIMAL_LONGITUDE"])
    md = mindist(bc.LAT.to_numpy(), bc.LONG.to_numpy(), (g.DECIMAL_LATITUDE.to_numpy(), g.DECIMAL_LONGITUDE.to_numpy()))
    pos=(md<=2)&dn; neg=(md>=10)&(~dn); keep=pos|neg
    ybc = pos[keep].astype(int); Xb = Xbc[keep]
    mbc = make(); mbc.fit(Xb, ybc)

    gu = mrds[mrds.dep_type.str.contains(pat,regex=True,na=False)|mrds.model.str.contains(pat,regex=True,na=False)]
    if len(gu)<20: continue
    mdu = mindist(us.LAT.to_numpy(), us.LONG.to_numpy(), (gu.latitude.to_numpy(), gu.longitude.to_numpy()))
    sel = (mdu<=10)|(mdu>=50)
    yu = (mdu<=10)[sel].astype(int); Xu = Xus[sel]
    if yu.sum()<50: continue

    # 美国内部再按空间块划：适应集 / 评估集
    ublk = (np.floor(us.LAT.to_numpy()[sel]).astype(int).astype(str)+"_"+
            np.floor(us.LONG.to_numpy()[sel]).astype(int).astype(str))
    ub = pd.factorize(ublk)[0]
    rng = np.random.default_rng(0)
    adapt_blocks = rng.choice(np.unique(ub), size=max(2,int(len(np.unique(ub))*0.3)), replace=False)
    a_mask = np.isin(ub, adapt_blocks)
    e_mask = ~a_mask
    if yu[e_mask].sum()<30: continue

    row={"family":name}
    row["bc_only"] = roc_auc_score(yu[e_mask], mbc.predict_proba(Xu[e_mask])[:,1])
    for frac in (0.10, 0.25, 0.50):
        # 从适应集里取 frac 比例的正/负样本
        idx_a = np.where(a_mask)[0]
        pos_a = idx_a[yu[idx_a]==1]; neg_a = idx_a[yu[idx_a]==0]
        rng2 = np.random.default_rng(1)
        take_p = rng2.choice(pos_a, size=max(5,int(len(pos_a)*frac)), replace=False)
        take_n = rng2.choice(neg_a, size=max(50,int(len(neg_a)*frac)), replace=False)
        add = np.concatenate([take_p, take_n])
        Xtr = np.vstack([Xb, Xu[add]]); ytr = np.concatenate([ybc, yu[add]])
        w = np.concatenate([np.ones(len(ybc)), np.full(len(add), max(1.0, len(ybc)/len(add)*0.3))])
        m2 = make(); m2.fit(Xtr, ytr, sample_weight=w)
        row[f"frac_{int(frac*100)}"] = roc_auc_score(yu[e_mask], m2.predict_proba(Xu[e_mask])[:,1])
    print(f"  {name:<13}{row['bc_only']:>9.3f}{row['frac_10']:>10.3f}{row['frac_25']:>8.3f}{row['frac_50']:>8.3f}", flush=True)
    rows.append(row)
pd.DataFrame(rows).to_csv(ROOT/"out"/"fewshot_transfer.csv", index=False, encoding="utf-8-sig")
print("\n（评估集始终是美国未参与训练的空间块）", flush=True)
print("已存 out/fewshot_transfer.csv", flush=True)