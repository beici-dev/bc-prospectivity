# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
import pathlib
ROOT = pathlib.Path(r"<local-path>")
import numpy as np, pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, GroupKFold
from sklearn.metrics import roc_auc_score

fr = fetch_california_housing(as_frame=True).frame
y = (fr.MedHouseVal > fr.MedHouseVal.quantile(0.80)).astype(int).to_numpy()
lat, lon = fr.Latitude.to_numpy(), fr.Longitude.to_numpy()

LONG  = ["MedInc","HouseAge"]                                   # 相关程 >100 km
SHORT = ["AveRooms","AveBedrms","Population","AveOccup"]         # 相关程 2-5 km
ALL   = LONG + SHORT

def make():
    return HistGradientBoostingClassifier(learning_rate=0.08, max_iter=150, max_leaf_nodes=31,
        min_samples_leaf=40, l2_regularization=1.0, class_weight="balanced", random_state=42)

def cv(X, folds):
    oof = np.zeros(len(y))
    for tr, te in folds:
        m = make(); m.fit(X[tr], y[tr]); oof[te] = m.predict_proba(X[te])[:,1]
    return roc_auc_score(y, oof)

BS = 0.5
blk = (np.floor(lat/BS).astype(int).astype(str)+"_"+np.floor(lon/BS).astype(int).astype(str))
rf = list(StratifiedKFold(5, shuffle=True, random_state=0).split(np.zeros(len(y)), y))
sf = list(GroupKFold(n_splits=5).split(np.zeros(len(y)), y, blk))

print(f"{'特征组':<28}{'个数':>5}{'随机CV':>9}{'空间CV':>9}{'虚高':>9}", flush=True)
rows=[]
for name, cols in [("长程 (MedInc, HouseAge)", LONG),
                   ("短程 (Rooms/Bedrms/Pop/Occup)", SHORT),
                   ("全部六列", ALL)]:
    X = fr[cols].to_numpy(np.float32)
    r = cv(X, rf); s = cv(X, sf)
    print(f"{name:<28}{len(cols):>5}{r:>9.4f}{s:>9.4f}{r-s:>+9.4f}", flush=True)
    rows.append({"group":name,"n":len(cols),"random":r,"spatial":s,"inflation":r-s})
pd.DataFrame(rows).to_csv(ROOT/"out"/"california_range_groups.csv", index=False, encoding="utf-8-sig")
print("\n已存 out/california_range_groups.csv", flush=True)