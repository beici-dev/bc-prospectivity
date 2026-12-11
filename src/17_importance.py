# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
import sys
import pathlib
ROOT = pathlib.Path(__file__).resolve().parent.parent
(ROOT / "out").mkdir(exist_ok=True)
import pandas as pd, numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.inspection import permutation_importance

X  = pd.read_parquet(ROOT/"out"/"features2.parquet")
sd = pd.read_parquet(ROOT/"data"/"samples_dist.parquet")
df = pd.read_parquet(ROOT/"data"/"litho.parquet")
s  = df.merge(sd[["MASTERID","dist_por_km"]], on="MASTERID", how="inner")
msk = (s.dist_por_km.to_numpy() <= 2) | (s.dist_por_km.to_numpy() >= 10)
y = np.where(s.dist_por_km.to_numpy() <= 2, 1, 0)[msk].astype(int)
blk = (np.floor(s.LAT.to_numpy()[msk]).astype(int).astype(str) + "_" +
       np.floor(s.LONG.to_numpy()[msk]).astype(int).astype(str))
COLS = [c for c in X.columns if not c.startswith("R_")]
Xa = X[COLS].to_numpy(dtype=np.float32)[msk]

def make():
    return HistGradientBoostingClassifier(learning_rate=0.06, max_iter=200, max_leaf_nodes=31,
        min_samples_leaf=40, l2_regularization=1.0, class_weight="balanced", random_state=42)

acc = []
for i, (tr, te) in enumerate(GroupKFold(n_splits=5).split(Xa, y, blk)):
    m = make(); m.fit(Xa[tr], y[tr])
    pi = permutation_importance(m, Xa[te], y[te], scoring="roc_auc", n_repeats=3, random_state=0)
    acc.append(pi.importances_mean); print(f"fold {i} done", flush=True)

A = np.array(acc)
imp = pd.DataFrame({"feature": COLS, "mean": A.mean(axis=0), "std": A.std(axis=0)}).sort_values("mean", ascending=False)
imp.to_csv(ROOT/"out"/"importance_5fold.csv", index=False, encoding="utf-8-sig")
print("\n=== 5-fold mean importance (top 15) ===", flush=True)
for _, r in imp.head(15).iterrows():
    print(f"  {r.feature:<16} {r['mean']:+.4f} ± {r['std']:.4f}", flush=True)
print("\n=== least useful (6) ===", flush=True)
for _, r in imp.tail(6).iterrows():
    print(f"  {r.feature:<16} {r['mean']:+.4f} ± {r['std']:.4f}", flush=True)
one = pd.read_csv(ROOT/"out"/"importance.csv")[["feature","mean"]].rename(columns={"mean":"single"})
mrg = imp.merge(one, on="feature")
print(f"\nsingle-fold vs 5-fold rank corr r = {np.corrcoef(mrg['mean'], mrg['single'])[0,1]:.3f}", flush=True)
print(f"single-fold top: {one.sort_values('single',ascending=False).iloc[0].feature}", flush=True)
print(f"5-fold top:      {imp.iloc[0].feature}", flush=True)