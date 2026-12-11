# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
import sys
import pathlib
ROOT = pathlib.Path(r"<local-path>")
(ROOT/"out").mkdir(exist_ok=True)
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

us = pd.read_parquet(ROOT/"data"/"us_ngs.parquet")
bc = pd.read_parquet(ROOT/"data"/"litho.parquet")
bc = bc[bc.TYPE2.isin(["STRM","LAKE"])].dropna(subset=["LAT","LONG"]).reset_index(drop=True)
sd = pd.read_parquet(ROOT/"data"/"samples_dist.parquet")
bc = bc.merge(sd[["MASTERID","dist_por_km"]], on="MASTERID", how="inner")

MAJORS = {"AL","CA","FE","K","MG","NA","P","TI"}
us_el = {c.split("_")[0].upper(): c for c in us.columns if c.upper().endswith("_ICP40")}
bc_el = {}
for c in bc.columns:
    for suf in ("_ICP_PPM","_ICP_PCT","_ICP_PPB"):
        if c.endswith(suf): bc_el[c[:-len(suf)].upper()] = (c, suf)
common = sorted(set(us_el) & set(bc_el))
print(f"共有元素 {len(common)}", flush=True)

def build(df, el_map, is_bc):
    out = {}
    for e in common:
        if is_bc:
            col, suf = el_map[e]
            v = pd.to_numeric(df[col], errors="coerce").astype(float)
            neg = v < 0
            if neg.any(): v = v.where(~neg, v[neg].abs().median()/2)
            if suf == "_ICP_PPB": v = v / 1000.0        # ppb -> ppm
        else:
            col = el_map[e]
            v = pd.to_numeric(df[col], errors="coerce").astype(float)
            neg = v < 0
            if neg.any(): v = v.where(~neg, v[neg].abs().median()/2)
        out[e] = v
    X = pd.DataFrame(out)
    return np.log(X.where(X > 0))

Xbc = build(bc, bc_el, True); Xus = build(us, us_el, False)
print("BC 特征", Xbc.shape, " 美国特征", Xus.shape, flush=True)

# 美国标签：距美国斑岩铜 <=10 km（NGS 采样密度 1/289 km²，比 BC 粗 20 倍）
dus = pd.read_csv(ROOT/"out"/"us_porphyry_cu.csv")
def hav(a1,o1,a2,o2):
    R=6371.0; p1,p2=np.radians(a1),np.radians(a2)
    x=np.sin((p2-p1)/2)**2+np.cos(p1)*np.cos(p2)*np.sin(np.radians(o2-o1)/2)**2
    return 2*R*np.arcsin(np.sqrt(x))
md = np.full(len(us), np.inf)
for a,b in zip(dus.latitude.to_numpy(), dus.longitude.to_numpy()):
    np.minimum(md, hav(us.LAT.to_numpy(), us.LONG.to_numpy(), a, b), out=md)
us = us.assign(dist=md)
for r in (2,5,10,20):
    print(f"  美国样点距斑岩铜 <= {r:2d} km: {(md<=r).sum()}", flush=True)

pos = md <= 10; neg = md >= 50
print(f"\n美国评估集: 正 {pos.sum()}  负 {neg.sum()}", flush=True)

# BC 训练
msk = (bc.dist_por_km.to_numpy()<=2)|(bc.dist_por_km.to_numpy()>=10)
ybc = np.where(bc.dist_por_km.to_numpy()<=2,1,0)[msk]
Xb = Xbc.to_numpy(np.float32)[msk]
print(f"BC 训练: {Xb.shape}  正 {int(ybc.sum())}", flush=True)

m = HistGradientBoostingClassifier(learning_rate=0.06, max_iter=200, max_leaf_nodes=31,
    min_samples_leaf=40, l2_regularization=1.0, class_weight="balanced", random_state=42)
m.fit(Xb, ybc)

# --- A. 原始值直接迁移 ---
Xus_a = Xus.to_numpy(np.float32)
sel = pos | neg
sc = m.predict_proba(Xus_a[sel])[:,1]
aucA = roc_auc_score(pos[sel].astype(int), sc)
print(f"\nA 原始值直接迁移     AUC {aucA:.3f}", flush=True)

# --- B. 各自数据集内做 z 标准化 ---
def z(Xtr, Xte):
    mu = np.nanmean(Xtr, axis=0); sd_ = np.nanstd(Xtr, axis=0)
    sd_[sd_==0] = 1
    f = lambda A: (A - mu) / sd_
    return f(Xtr), f(Xte)
Xb_z, Xus_z = z(Xb, Xus_a)
m2 = HistGradientBoostingClassifier(learning_rate=0.06, max_iter=200, max_leaf_nodes=31,
    min_samples_leaf=40, l2_regularization=1.0, class_weight="balanced", random_state=42)
m2.fit(Xb_z, ybc)
sc2 = m2.predict_proba(Xus_z[sel])[:,1]
aucB = roc_auc_score(pos[sel].astype(int), sc2)
print(f"B 各自 z 标准化后    AUC {aucB:.3f}", flush=True)

# --- C. 对照：BC 内部同分布（上界）---
Xus_c = Xbc.to_numpy(np.float32)[msk]
sc3 = m.predict_proba(Xus_c)[:,1]
aucC = roc_auc_score(ybc, sc3)
print(f"C 对照（BC 自身）    AUC {aucC:.3f}", flush=True)
print(f"\n跨国损失: {aucA-aucC:+.3f}（原始）/ {aucB-aucC:+.3f}（标准化后）", flush=True)