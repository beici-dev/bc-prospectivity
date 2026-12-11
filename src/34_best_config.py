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

X  = pd.read_parquet(ROOT/"out"/"features2.parquet")
ct = pd.read_parquet(ROOT/"data"/"catchment.parquet")
df = pd.read_parquet(ROOT/"data"/"litho.parquet")
sd = pd.read_parquet(ROOT/"data"/"samples_dist.parquet")
mf = pd.read_csv(ROOT/"data"/"minfile.csv", encoding="utf-8-sig", skipinitialspace=True, low_memory=False)
mf.columns=[c.strip() for c in mf.columns]
for c in ("DEPOSIT_TYPE_CODE1","STATUS_DESCRIPTION"): mf[c]=mf[c].astype(str).str.strip()

s = df.merge(sd[["MASTERID","dist_por_km"]], on="MASTERID", how="inner").merge(
        ct[["MASTERID","downstream"]], on="MASTERID", how="left")
d  = s.dist_por_km.to_numpy()
dn = s.downstream.fillna(False).to_numpy()
la, lo = s.LAT.to_numpy(), s.LONG.to_numpy()
COLS = [c for c in X.columns if not c.startswith("R_")]
Xa = X[COLS].to_numpy(dtype=np.float32)
blk_all = (np.floor(la).astype(int).astype(str)+"_"+np.floor(lo).astype(int).astype(str))

def make():
    return HistGradientBoostingClassifier(learning_rate=0.06, max_iter=250, max_leaf_nodes=31,
        min_samples_leaf=40, l2_regularization=1.0, class_weight="balanced", random_state=42)

def capture(y, sc, frac=0.10):
    o=np.argsort(-sc); k=int(len(y)*frac); return float(y[o[:k]].sum()/y.sum())

# ---------- 最优配置：下游 且 <=5 km ----------
POS = dn & (d <= 5)
NEG = (d >= 10) & (~dn)
keep = POS | NEG
y = POS[keep].astype(int)
blk = blk_all[keep]
Xk = Xa[keep]
print(f"最优配置  正 {int(y.sum()):,}  负 {int((y==0).sum()):,}  块 {len(np.unique(blk))}", flush=True)

# 1) 空间分块 CV
oof = np.zeros(len(y))
for tr,te in GroupKFold(n_splits=5).split(Xk, y, blk):
    m=make(); m.fit(Xk[tr],y[tr]); oof[te]=m.predict_proba(Xk[te])[:,1]
auc = roc_auc_score(y, oof); cap = capture(y, oof)
print(f"\n1) 空间分块 CV      AUC {auc:.3f}   10%捕获 {cap*100:.1f}%", flush=True)

# 2) bootstrap CI（按块）
rng=np.random.default_rng(42); u=np.unique(blk); ib={b:np.where(blk==b)[0] for b in u}
aucs=[];caps=[]
for _ in range(600):
    pk=rng.choice(u,size=len(u),replace=True); i=np.concatenate([ib[b] for b in pk])
    if y[i].sum()<20 or y[i].sum()==len(i): continue
    aucs.append(roc_auc_score(y[i],oof[i])); caps.append(capture(y[i],oof[i]))
print(f"   95% CI           AUC [{np.percentile(aucs,2.5):.3f}, {np.percentile(aucs,97.5):.3f}]"
      f"   捕获 [{np.percentile(caps,2.5)*100:.1f}%, {np.percentile(caps,97.5)*100:.1f}%]", flush=True)

# 3) 真实留出（25 km 内无严格矿床）
strict = mf[mf.DEPOSIT_TYPE_CODE1.isin(("L01","L02","L03","L04")) &
            mf.STATUS_DESCRIPTION.isin(("Producer","Past Producer","Developed Prospect"))]
strict = strict.dropna(subset=["DECIMAL_LATITUDE","DECIMAL_LONGITUDE"])
def hav(a1,o1,a2,o2):
    R=6371.0; p1,p2=np.radians(a1),np.radians(a2)
    x=np.sin((p2-p1)/2)**2+np.cos(p1)*np.cos(p2)*np.sin(np.radians(o2-o1)/2)**2
    return 2*R*np.arcsin(np.sqrt(x))
md=np.full(len(s),np.inf)
for a,b in zip(strict.DECIMAL_LATITUDE.to_numpy(), strict.DECIMAL_LONGITUDE.to_numpy()):
    np.minimum(md, hav(la,lo,a,b), out=md)
tr_ok = (md>=25) & keep
m = make(); m.fit(Xk[tr_ok[keep]], y[tr_ok[keep]])
sc = m.predict_proba(Xa)[:,1]
test = md<=2; bg = (d>=10)&(~dn)
sel = test|bg
auc_h = roc_auc_score(test[sel].astype(int), sc[sel])
pct = (sc[:,None] > sc[test][None,:]).mean(axis=0)
print(f"\n3) 真实留出（25km） AUC {auc_h:.3f}   中位百分位 {np.median(pct)*100:.1f}%", flush=True)
o=np.argsort(-sc); rk=np.empty(len(sc),int); rk[o]=np.arange(len(sc))
for frac in (0.05,0.10,0.20):
    k=int(len(sc)*frac); caught=(rk[test]<k).sum()
    print(f"   圈定 {frac*100:2.0f}% → 覆盖 {caught/test.sum()*100:4.1f}% 真实矿床样点  ({caught/test.sum()/frac:.1f}× 随机)", flush=True)

pd.DataFrame([{"auc":auc,"cap10":cap,"holdout_auc":auc_h,
               "auc_lo":float(np.percentile(aucs,2.5)),"auc_hi":float(np.percentile(aucs,97.5))}]
             ).to_csv(ROOT/"out"/"best_config.csv", index=False, encoding="utf-8-sig")
print("\n已存 out/best_config.csv", flush=True)