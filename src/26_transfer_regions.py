# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
import sys
import pathlib
ROOT = pathlib.Path(__file__).resolve().parent.parent
(ROOT/"out").mkdir(exist_ok=True)
import pandas as pd, numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

X  = pd.read_parquet(ROOT/"out"/"features2.parquet")
sd = pd.read_parquet(ROOT/"data"/"samples_dist.parquet")
df = pd.read_parquet(ROOT/"data"/"litho.parquet")
s  = df.merge(sd[["MASTERID","dist_por_km"]], on="MASTERID", how="inner")
d  = s.dist_por_km.to_numpy()
la, lo = s.LAT.to_numpy(), s.LONG.to_numpy()
COLS = [c for c in X.columns if not c.startswith("R_")]
Xa = X[COLS].to_numpy(dtype=np.float32)
msk = (d <= 2) | (d >= 10)
y = np.where(d <= 2, 1, 0)[msk].astype(int)
Xm = Xa[msk]; lam = la[msk]; lom = lo[msk]
print(f"样点 {msk.sum()}  正 {int(y.sum())}", flush=True)

def make():
    return HistGradientBoostingClassifier(learning_rate=0.06, max_iter=200, max_leaf_nodes=31,
        min_samples_leaf=40, l2_regularization=1.0, class_weight="balanced", random_state=42)

def transfer(tr, te, tag):
    if y[tr].sum() < 40 or y[te].sum() < 40:
        print(f"  {tag:<26} 正样本不足（训 {int(y[tr].sum())} / 测 {int(y[te].sum())}）", flush=True); return
    m = make(); m.fit(Xm[tr], y[tr])
    sc = m.predict_proba(Xm[te])[:,1]
    auc = roc_auc_score(y[te], sc); o=np.argsort(-sc); k=int(len(sc)*0.10)
    cap = y[te][o[:k]].sum()/y[te].sum()
    print(f"  {tag:<26} 训正 {int(y[tr].sum()):4d} 测正 {int(y[te].sum()):4d}  AUC {auc:.3f}  10%捕获 {cap*100:5.1f}%", flush=True)

print("\n=== 四象限留一 ===", flush=True)
lat_med, lon_med = 55.0, -124.0
quads = {
 "NW": (lam>=lat_med)&(lom<lon_med), "NE": (lam>=lat_med)&(lom>=lon_med),
 "SW": (lam<lat_med)&(lom<lon_med),  "SE": (lam<lat_med)&(lom>=lon_med),
}
for q, selq in quads.items():
    transfer(~selq, selq, f"留出 {q}")

print("\n=== 东西方向 ===", flush=True)
transfer(lom < lon_med, lom >= lon_med, "西 → 东")
transfer(lom >= lon_med, lom < lon_med, "东 → 西")

print("\n=== 南北方向（复核）===", flush=True)
transfer(lam < lat_med, lam >= lat_med, "南 → 北")
transfer(lam >= lat_med, lam < lat_med, "北 → 南")

print("\n=== 随机划分（对照，不应报这个）===", flush=True)
rng = np.random.default_rng(0); idx = rng.permutation(len(y)); cut = int(len(y)*0.7)
tr = np.zeros(len(y), bool); tr[idx[:cut]] = True
transfer(tr, ~tr, "随机 70/30")