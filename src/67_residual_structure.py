# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
import pathlib
ROOT = pathlib.Path(r"<local-path>")
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, GroupKFold
from sklearn.metrics import roc_auc_score

def make():
    return HistGradientBoostingClassifier(learning_rate=0.08, max_iter=150, max_leaf_nodes=31,
        min_samples_leaf=40, l2_regularization=1.0, class_weight="balanced", random_state=42)

def oof_pred(X, y):
    oof = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
        m = make(); m.fit(X[tr], y[tr]); oof[te] = m.predict_proba(X[te])[:,1]
    return oof

def residual_structure(resid, groups):
    """残差的空间结构：组间平方和 / 总平方和（eta²）"""
    s = pd.Series(resid); g = pd.Series(groups)
    grand = s.mean()
    ss_between = sum(len(grp) * (grp.mean()-grand)**2 for _, grp in s.groupby(g))
    ss_total = ((s-grand)**2).sum()
    return ss_between/ss_total

print("=" * 62, flush=True)

# ---- California ----
from sklearn.datasets import fetch_california_housing
fr = fetch_california_housing(as_frame=True).frame
y = (fr.MedHouseVal > fr.MedHouseVal.quantile(0.80)).astype(int).to_numpy()
X = fr[["MedInc","HouseAge","AveRooms","AveBedrms","Population","AveOccup"]].to_numpy(np.float32)
lat, lon = fr.Latitude.to_numpy(), fr.Longitude.to_numpy()
p = oof_pred(X, y)
blk = (np.floor(lat/0.5).astype(int).astype(str)+"_"+np.floor(lon/0.5).astype(int).astype(str))
eta = residual_structure(y - p, blk)
print(f"California（六列社会经济，无坐标）", flush=True)
print(f"  随机 CV AUC     {roc_auc_score(y, p):.4f}", flush=True)
print(f"  残差空间结构 eta² {eta:.4f}", flush=True)

# ---- Covertype ----
df = pd.read_csv(ROOT/"data"/"covertype"/"covtype.data.gz", header=None, compression="gzip")
QUANT = ["Elevation","Aspect","Slope","HDist_Hydro","VDist_Hydro","HDist_Road",
         "Hillshade_9am","Hillshade_noon","Hillshade_3pm","HDist_Fire"]
df.columns = QUANT + [f"Wild_{i}" for i in range(1,5)] + [f"Soil_{i}" for i in range(1,41)] + ["Cover"]
SOIL = [f"Soil_{i}" for i in range(1,41)]
yc = (df.Cover == 1).astype(int).to_numpy()
Xc = df[QUANT + SOIL].to_numpy(np.float32)
pc = oof_pred(Xc, yc)
blkc = (np.arange(len(yc)) // 5000).astype(int)
eta_c = residual_structure(yc - pc, blkc)
print(f"\nCovertype（分位数 + 土壤，无荒野区）", flush=True)
print(f"  随机 CV AUC     {roc_auc_score(yc, pc):.4f}", flush=True)
print(f"  残差空间结构 eta² {eta_c:.4f}", flush=True)

print("\n" + "=" * 62, flush=True)
print(f"加州     eta² = {eta:.4f}   虚高 +0.005", flush=True)
print(f"Covertype eta² = {eta_c:.4f}   虚高 +0.039", flush=True)
pd.DataFrame([{"dataset":"California","eta2":eta,"inflation":0.0053},
              {"dataset":"Covertype","eta2":eta_c,"inflation":0.0388}]).to_csv(
    ROOT/"out"/"residual_structure.csv", index=False, encoding="utf-8-sig")