# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
import sys
import pathlib
ROOT = pathlib.Path(r"<local-path>")
(ROOT/"out").mkdir(exist_ok=True)
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold, StratifiedKFold
from libpysal.weights import KNN
from esda.moran import Moran

X  = pd.read_parquet(ROOT/"out"/"features2.parquet")
ct = pd.read_parquet(ROOT/"data"/"catchment.parquet")
df = pd.read_parquet(ROOT/"data"/"litho.parquet")
sd = pd.read_parquet(ROOT/"data"/"samples_dist.parquet")
s  = df.merge(sd[["MASTERID","dist_por_km"]], on="MASTERID", how="inner").merge(
        ct[["MASTERID","downstream"]], on="MASTERID", how="left")
d  = s.dist_por_km.to_numpy()
dn = s.downstream.fillna(False).to_numpy()
la, lo = s.LAT.to_numpy(), s.LONG.to_numpy()
COLS = [c for c in X.columns if not c.startswith("R_")]
Xa = X[COLS].to_numpy(dtype=np.float32)

keep = (d<=2) | ((d>=10)&(~dn))
y = (d<=2)[keep].astype(int)
laK, loK = la[keep], lo[keep]
Xk = Xa[keep]
print(f"评估集 {len(y):,}  正 {int(y.sum()):,}", flush=True)

# 空间权重：经纬度投影后 KNN
coords = np.column_stack([loK*np.cos(np.radians(laK)), laK])
w = KNN.from_array(coords, k=8)
w.transform = "r"
print(f"权重矩阵: {w.n} 个观测, 平均邻居 {w.mean_neighbors:.1f}", flush=True)

# 1) 目标变量本身的自相关
mi_y = Moran(y, w, permutations=999)
print(f"\n1) 目标变量 Moran's I = {mi_y.I:.4f}  (p={mi_y.p_sim:.3f})", flush=True)

def make():
    return HistGradientBoostingClassifier(learning_rate=0.06, max_iter=200, max_leaf_nodes=31,
        min_samples_leaf=40, l2_regularization=1.0, class_weight="balanced", random_state=42)

def oof_of(spatial, blkdeg=1.0):
    blk = (np.floor(laK/blkdeg).astype(int).astype(str)+"_"+np.floor(loK/blkdeg).astype(int).astype(str))
    it = (GroupKFold(n_splits=5).split(Xk, y, blk) if spatial
          else StratifiedKFold(n_splits=5, shuffle=True, random_state=0).split(Xk, y))
    o = np.zeros(len(y))
    for tr,te in it:
        m=make(); m.fit(Xk[tr],y[tr]); o[te]=m.predict_proba(Xk[te])[:,1]
    return o

# 2) 残差的自相关：随机 CV vs 空间 CV
from sklearn.metrics import roc_auc_score
resid_rows = []
for tag, sp in [("random_cv", False), ("spatial_cv_1deg", True)]:
    o = oof_of(sp)
    res = y - o
    mi = Moran(res, w, permutations=999)
    print(f"2) {tag:<14} AUC {roc_auc_score(y,o):.3f}   残差 Moran's I = {mi.I:+.4f}  (p={mi.p_sim:.3f})", flush=True)
    resid_rows.append({"scheme": tag, "auc": roc_auc_score(y, o), "moran_resid": mi.I, "p": mi.p_sim})
pd.DataFrame(resid_rows).to_csv(ROOT/"out"/"moran_residual.csv", index=False, encoding="utf-8-sig")
print("→ out/moran_residual.csv", flush=True)

# 3) 块大小 vs 残差自相关
print("\n3) 块大小与残差自相关（块越大，残差越接近白噪声）", flush=True)
print(f"   {'块':>6}{'AUC':>9}{'残差 Moran I':>16}{'p':>8}", flush=True)
rows=[]
for b in (0.5, 1.0, 1.5, 2.0, 3.0):
    o = oof_of(True, b)
    mi = Moran(y - o, w, permutations=499)
    print(f"   {b:>6.1f}{roc_auc_score(y,o):>9.3f}{mi.I:>+16.4f}{mi.p_sim:>8.3f}", flush=True)
    rows.append({"block_deg":b,"auc":roc_auc_score(y,o),"moran_resid":mi.I,"p":mi.p_sim})
pd.DataFrame(rows).to_csv(ROOT/"out"/"moran_by_block.csv", index=False, encoding="utf-8-sig")
print("\n已存 out/moran_by_block.csv", flush=True)