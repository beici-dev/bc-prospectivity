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
auc_strict = roc_auc_score(strict_pos[sel].astype(int), oof[sel])
print(f"AUC  strict-deposit vs background = {auc_strict:.3f}")

pos_all = (d_all<=2); sel2 = pos_all | bg
auc_loose = roc_auc_score(pos_all[sel2].astype(int), oof[sel2])
print(f"AUC  loose-positive vs background  = {auc_loose:.3f}")
pd.DataFrame([
    {"definition": "loose_all_occurrences", "n_pos": int(pos_all[sel2].sum()), "auc": auc_loose},
    {"definition": "strict_producer_or_developed", "n_pos": int(strict_pos[sel].sum()), "auc": auc_strict},
    {"definition": "delta_loose_minus_strict", "n_pos": None, "auc": auc_loose - auc_strict},
]).to_csv(str(ROOT / "out" / "label_strict_effect.csv"), index=False, encoding="utf-8-sig")

# Training labels restricted to the 195 strict deposits (117 positives), evaluated on the same
# strict-deposit test set. This is the experiment behind the -0.184 "task definition" bar.
# Background is defined relative to the strict deposits themselves (d_str), not to every occurrence,
# so a sample near a non-strict showing is not silently treated as a negative.
bg_s = (d_str >= 10)
sel_s = strict_pos | bg_s
y_s = np.full(len(s), -1); y_s[d_str<=2] = 1; y_s[bg_s] = 0
msk_s = y_s >= 0
gg_s = (np.floor(la[msk_s]).astype(int).astype(str) + "_" +
        np.floor(lo[msk_s]).astype(int).astype(str))
oof_s = np.full(len(s), np.nan)
idx_s = np.where(msk_s)[0]
for tr, te in GroupKFold(n_splits=5).split(Xd[msk_s], y_s[msk_s], gg_s):
    m = HistGradientBoostingClassifier(learning_rate=0.06, max_iter=250, max_leaf_nodes=31,
        min_samples_leaf=40, l2_regularization=1.0, class_weight="balanced", random_state=42)
    m.fit(Xd[msk_s][tr], y_s[msk_s][tr])
    oof_s[idx_s[te]] = m.predict_proba(Xd[msk_s][te])[:, 1]
auc_strict_train = roc_auc_score(strict_pos[sel_s].astype(int), oof_s[sel_s])
print(f"AUC  trained on strict labels only = {auc_strict_train:.3f}", flush=True)
rows = pd.read_csv(str(ROOT / "out" / "label_strict_effect.csv"))
rows = pd.concat([rows, pd.DataFrame([
    {"definition": "train_strict_eval_strict", "n_pos": int(strict_pos[sel].sum()),
     "auc": auc_strict_train},
    {"definition": "delta_loose_minus_strict_train", "n_pos": None,
     "auc": auc_loose - auc_strict_train},
])], ignore_index=True)
rows.to_csv(str(ROOT / "out" / "label_strict_effect.csv"), index=False, encoding="utf-8-sig")
print("已存 out/label_strict_effect.csv", flush=True)
np.save(str(ROOT / "out" / "oof_loose.npy"), oof)