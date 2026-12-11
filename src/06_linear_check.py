# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
import sys, time
import pathlib
ROOT = pathlib.Path(__file__).resolve().parent.parent
(ROOT / "out").mkdir(exist_ok=True)
import pandas as pd, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

X  = pd.read_parquet(ROOT/"out"/"features2.parquet")
sd = pd.read_parquet(ROOT/"data"/"samples_dist.parquet")
df = pd.read_parquet(ROOT/"data"/"litho.parquet")
s  = df.merge(sd[["MASTERID","dist_por_km"]], on="MASTERID", how="inner")
msk = (s.dist_por_km.to_numpy() <= 2) | (s.dist_por_km.to_numpy() >= 10)
y = np.where(s.dist_por_km.to_numpy() <= 2, 1, 0)[msk].astype(int)
blk = (np.floor(s.LAT.to_numpy()[msk]).astype(int).astype(str) + "_" +
       np.floor(s.LONG.to_numpy()[msk]).astype(int).astype(str))
COLS = [c for c in X.columns if not c.startswith("R_")]
XA = X[COLS].to_numpy(dtype=np.float64)[msk]
XN = s[COLS].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)[msk]

def run(Xd):
    oof = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=5).split(Xd, y, blk):
        med = np.nanmedian(Xd[tr], axis=0)
        def fill(A, med=med):
            A = A.copy(); i = np.where(np.isnan(A)); A[i] = np.take(med, i[1]); return A
        p = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced", C=0.1))
        p.fit(fill(Xd[tr]), y[tr]); oof[te] = p.predict_proba(fill(Xd[te]))[:, 1]
    return roc_auc_score(y, oof)

a = run(XA); b = run(XN)
print(f"逻辑回归 + 空间CV", flush=True)
print(f"  log + DL/2 : AUC {a:.3f}", flush=True)
print(f"  原值       : AUC {b:.3f}", flush=True)
print(f"  差距       : {b-a:+.3f}", flush=True)
pd.DataFrame([{"处理":"log+DL/2","auc":a},{"处理":"原值","auc":b}]).to_csv(
    ROOT/"out"/"linear_check.csv", index=False, encoding="utf-8-sig")