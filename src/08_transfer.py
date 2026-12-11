# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
import io, sys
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

def hav(la1,lo1,la2,lo2):
    R=6371.0; p1,p2=np.radians(la1),np.radians(la2)
    a=np.sin((p2-p1)/2)**2+np.cos(p1)*np.cos(p2)*np.sin(np.radians(lo2-lo1)/2)**2
    return 2*R*np.arcsin(np.sqrt(a))

por = mf[mf.DEPOSIT_TYPE_CODE1.isin(("L01","L02","L03","L04"))].dropna(subset=["DECIMAL_LATITUDE","DECIMAL_LONGITUDE"])
strict = por[por.STATUS_DESCRIPTION.isin(("Producer","Past Producer","Developed Prospect"))]
print(f"porphyry total {len(por)}, strict {len(strict)}")

la, lo = s.LAT.to_numpy(), s.LONG.to_numpy()
d_all = s.dist_por_km.to_numpy()
md = np.full(len(s), np.inf)
for a,b in zip(strict.DECIMAL_LATITUDE.to_numpy(), strict.DECIMAL_LONGITUDE.to_numpy()):
    np.minimum(md, hav(la,lo,a,b), out=md)
d_str = md

y = np.full(len(s), -1); y[d_all<=2]=1; y[d_all>=10]=0
msk = y>=0
gg = (np.floor(la[msk]).astype(int).astype(str)+"_"+np.floor(lo[msk]).astype(int).astype(str))
Xd = X.to_numpy(dtype=np.float32)
print(f"train: pos {(y[msk]==1).sum()} neg {(y[msk]==0).sum()}")

oof = np.full(len(s), np.nan)
pos_idx = np.where(msk)[0]
for tr,te in GroupKFold(n_splits=5).split(Xd[msk], y[msk], gg):
    m = HistGradientBoostingClassifier(learning_rate=0.06, max_iter=250, max_leaf_nodes=31,
        min_samples_leaf=40, l2_regularization=1.0, class_weight="balanced", random_state=42)
    m.fit(Xd[msk][tr], y[msk][tr])
    oof[pos_idx[te]] = m.predict_proba(Xd[msk][te])[:,1]

strict_pos = (d_str<=2); bg = (d_all>=10)
sel = strict_pos | bg
print(f"strict pos {strict_pos.sum()}, background {bg.sum()}, NaN in sel {np.isnan(oof[sel]).sum()}")
print(f"AUC  strict-deposit vs background = {roc_auc_score(strict_pos[sel].astype(int), oof[sel]):.3f}")

pos_all = (d_all<=2); sel2 = pos_all | bg
print(f"AUC  loose-positive vs background  = {roc_auc_score(pos_all[sel2].astype(int), oof[sel2]):.3f}")
np.save(str(ROOT / "out" / "oof_loose.npy"), oof)