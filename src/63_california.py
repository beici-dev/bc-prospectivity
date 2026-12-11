# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
import sys
import pathlib
ROOT = pathlib.Path(r"<local-path>")
(ROOT/"out").mkdir(exist_ok=True)
import numpy as np, pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, GroupKFold
from sklearn.metrics import roc_auc_score

d = fetch_california_housing(as_frame=True)
df = d.frame
print("形状:", df.shape, flush=True)
print("列:", list(df.columns), flush=True)

y = (df.MedHouseVal > df.MedHouseVal.quantile(0.80)).astype(int).to_numpy()
NONSPATIAL = ["MedInc","HouseAge","AveRooms","AveBedrms","Population","AveOccup"]
SPATIAL = ["Latitude","Longitude"]
X_ns = df[NONSPATIAL].to_numpy(np.float32)
X_sp = df[NONSPATIAL + SPATIAL].to_numpy(np.float32)
lat, lon = df.Latitude.to_numpy(), df.Longitude.to_numpy()
print(f"正类 {y.sum():,} ({y.mean()*100:.1f}%)  — 定义为房价前 20%", flush=True)

def make():
    return HistGradientBoostingClassifier(learning_rate=0.08, max_iter=150, max_leaf_nodes=31,
        min_samples_leaf=40, l2_regularization=1.0, class_weight="balanced", random_state=42)

def cv(Xm, folds):
    oof = np.zeros(len(y))
    for tr, te in folds:
        m = make(); m.fit(Xm[tr], y[tr]); oof[te] = m.predict_proba(Xm[te])[:,1]
    return roc_auc_score(y, oof)

rand_folds = list(StratifiedKFold(5, shuffle=True, random_state=0).split(X_ns, y))
print("\n=== 随机 5 折 ===", flush=True)
r_ns = cv(X_ns, rand_folds); r_sp = cv(X_sp, rand_folds)
print(f"  不含坐标: {r_ns:.4f}    含坐标: {r_sp:.4f}", flush=True)

print("\n=== 空间分块 CV（块大小曲线）===", flush=True)
print(f"  {'块(度)':>8}{'块数':>7}{'不含坐标':>10}{'含坐标':>9}{'虚高(不含)':>12}{'虚高(含)':>10}", flush=True)
rows=[]
for bs in (0.25, 0.5, 1.0):
    blk = (np.floor(lat/bs).astype(int).astype(str)+"_"+np.floor(lon/bs).astype(int).astype(str))
    nb = len(np.unique(blk))
    if nb < 5: continue
    f = list(GroupKFold(n_splits=5).split(X_ns, y, blk))
    a_ns = cv(X_ns, f); a_sp = cv(X_sp, f)
    print(f"  {bs:>8.2f}{nb:>7}{a_ns:>10.4f}{a_sp:>9.4f}{r_ns-a_ns:>+12.4f}{r_sp-a_sp:>+10.4f}", flush=True)
    rows.append({"block_deg":bs,"n_blocks":nb,"random_no_coords":r_ns,"spatial_no_coords":a_ns,
                 "gap_no_coords":r_ns-a_ns,"random_coords":r_sp,"spatial_coords":a_sp,"gap_coords":r_sp-a_sp})
pd.DataFrame(rows).to_csv(ROOT/"out"/"california_housing.csv", index=False, encoding="utf-8-sig")
print("\n已存 out/california_housing.csv", flush=True)