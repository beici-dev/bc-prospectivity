# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
import sys
import pathlib
ROOT = pathlib.Path(__file__).resolve().parent.parent
(ROOT / "out").mkdir(exist_ok=True)
import pandas as pd, numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.metrics import roc_auc_score

# 特征（03_features.py 的输出，未掩码）与标签
X  = pd.read_parquet(ROOT/"out"/"features2.parquet")
sd = pd.read_parquet(ROOT/"data"/"samples_dist.parquet")
df = pd.read_parquet(ROOT/"data"/"litho.parquet")
s  = df.merge(sd[["MASTERID","dist_por_km"]], on="MASTERID", how="inner")
msk = (s.dist_por_km.to_numpy() <= 2) | (s.dist_por_km.to_numpy() >= 10)
y = np.where(s.dist_por_km.to_numpy() <= 2, 1, 0)[msk]
blk = (np.floor(s.LAT.to_numpy()[msk]).astype(int).astype(str) + "_" +
       np.floor(s.LONG.to_numpy()[msk]).astype(int).astype(str))

COLS = [c for c in X.columns if not c.startswith("R_")]   # 纯元素，保证与早期结果可比
Xc = X[COLS].to_numpy(dtype=np.float32)[msk]
print("特征", Xc.shape, " 正样本", int(y.sum()), f"({y.mean()*100:.2f}%)", " 空间块", len(np.unique(blk)), flush=True)

def make():
    return HistGradientBoostingClassifier(learning_rate=0.06, max_iter=250, max_leaf_nodes=31,
        min_samples_leaf=40, l2_regularization=1.0, class_weight="balanced", random_state=42)

def run(Xd, yd, groups, spatial):
    oof = np.zeros(len(yd))
    it = (GroupKFold(n_splits=5).split(Xd, yd, groups) if spatial
          else StratifiedKFold(n_splits=5, shuffle=True, random_state=0).split(Xd, yd))
    for tr, te in it:
        m = make(); m.fit(Xd[tr], yd[tr]); oof[te] = m.predict_proba(Xd[te])[:, 1]
    auc = roc_auc_score(yd, oof); o = np.argsort(-oof); r = {"auc": auc}
    for p in (0.05, 0.10, 0.20):
        k = int(len(yd)*p); c = yd[o[:k]].sum()/yd.sum()
        r[f"cap{int(p*100)}"] = c; r[f"lift{int(p*100)}"] = c/p
    return r

t0 = __import__("time").time()
a = run(Xc, y, blk, spatial=True)
print(f"\n[正确] 未检出 DL/2 + 空间分块 CV  ({__import__('time').time()-t0:.0f}s)", flush=True)
print(f"  AUC {a['auc']:.3f}", flush=True)
for p in (5,10,20):
    print(f"  圈定 {p:>2}% → 捕获 {a[f'cap{p}']*100:5.1f}%   提升 {a[f'lift{p}']:.1f}×", flush=True)

# 错误做法：负值当浓度 + 随机划分
raw = df.merge(sd[["MASTERID","dist_por_km"]], on="MASTERID", how="inner")
Xn_all = raw[COLS].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
Xn = Xn_all[msk]
b = run(Xn, y, None, spatial=False)
print(f"\n[错误] 负值当浓度 + 随机划分 CV", flush=True)
print(f"  AUC {b['auc']:.3f}", flush=True)
for p in (5,10,20):
    print(f"  圈定 {p:>2}% → 捕获 {b[f'cap{p}']*100:5.1f}%   提升 {b[f'lift{p}']:.1f}×", flush=True)

pd.DataFrame([{"方式":"正确 DL/2+空间CV", **a}, {"方式":"错误 原值+随机CV", **b}]).to_csv(
    ROOT/"out"/"baseline_result.csv", index=False, encoding="utf-8-sig")
print("\n已存 baseline_result.csv", flush=True)