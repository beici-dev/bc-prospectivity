# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
import sys, time
import pathlib
ROOT = pathlib.Path(__file__).resolve().parent.parent
(ROOT / "out").mkdir(exist_ok=True)
import pandas as pd, numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

X  = pd.read_parquet(ROOT/"out"/"features2.parquet")
sd = pd.read_parquet(ROOT/"data"/"samples_dist.parquet")
df = pd.read_parquet(ROOT/"data"/"litho.parquet")
s  = df.merge(sd[["MASTERID","dist_por_km"]], on="MASTERID", how="inner")
msk = (s.dist_por_km.to_numpy() <= 2) | (s.dist_por_km.to_numpy() >= 10)
y = np.where(s.dist_por_km.to_numpy() <= 2, 1, 0)[msk].astype(int)
la = s.LAT.to_numpy()[msk]; lo = s.LONG.to_numpy()[msk]
blk = (np.floor(la).astype(int).astype(str) + "_" + np.floor(lo).astype(int).astype(str))
COLS = [c for c in X.columns if not c.startswith("R_")]
Xr = X[COLS].to_numpy(dtype=np.float32)[msk]      # 已经是 log 值

# 局部背景：k 近邻中位数（用经纬度，1 度约 111 km，按 cos(lat) 校正经度）
t0 = time.time()
coords = np.column_stack([la, lo*np.cos(np.radians(la))])
K = 50
nn = NearestNeighbors(n_neighbors=K, n_jobs=8).fit(coords)
_, idx = nn.kneighbors(coords)
print(f"近邻索引完成 {time.time()-t0:.0f}s  形状 {idx.shape}", flush=True)

# 背景用未掩码的全量样点更合理，但为了简单先用掩码内样点（会略微低估背景质量）
Xan = np.empty_like(Xr)
for j in range(Xr.shape[1]):
    col = Xr[:, j]
    nb = col[idx]                                  # n × K
    bg = np.nanmedian(nb, axis=1)
    Xan[:, j] = col - bg                           # log 值的差 = log 比值
print(f"异常值计算完成 {time.time()-t0:.0f}s", flush=True)

def make():
    return HistGradientBoostingClassifier(learning_rate=0.06, max_iter=200, max_leaf_nodes=31,
        min_samples_leaf=40, l2_regularization=1.0, class_weight="balanced", random_state=42)

def cv(Xd, tag):
    oof = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=5).split(Xd, y, blk):
        m = make(); m.fit(Xd[tr], y[tr]); oof[te] = m.predict_proba(Xd[te])[:,1]
    auc = roc_auc_score(y, oof); o = np.argsort(-oof); k = int(len(y)*0.10)
    cap = y[o[:k]].sum()/y.sum()
    print(f"  {tag:<30} AUC {auc:.3f}  10%捕获 {cap*100:5.1f}%", flush=True)
    return auc, cap

print("\n=== 局部背景 vs 绝对含量 ===", flush=True)
a = cv(Xr, "绝对含量（当前做法）")
b = cv(Xan, "相对局部背景的异常值")
c = cv(np.hstack([Xr, Xan]), "两者都给")

print(f"\n  只用异常值:     {b[0]-a[0]:+.3f} AUC", flush=True)
print(f"  两者合并:       {c[0]-a[0]:+.3f} AUC", flush=True)
np.save(ROOT/"out"/"anomaly.npy", Xan)