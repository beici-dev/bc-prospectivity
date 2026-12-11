# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
import sys
import pathlib
ROOT = pathlib.Path(r"<local-path>")
import pandas as pd, numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

X  = pd.read_parquet(ROOT/"out"/"features2.parquet")
L  = pd.read_parquet(ROOT/"out"/"labels.parquet")
sd = pd.read_parquet(ROOT/"data"/"samples_dist.parquet")
df = pd.read_parquet(ROOT/"data"/"litho.parquet")
s  = df.merge(sd[["MASTERID","dist_por_km"]], on="MASTERID", how="inner")
msk = (s.dist_por_km.to_numpy()<=2)|(s.dist_por_km.to_numpy()>=10)
cols = [c for c in X.columns if not c.startswith("R_")]
Xbase = X[cols].to_numpy(dtype=np.float32)[msk]
y = L.y.to_numpy().astype(int); g = L.block.to_numpy()

def clean(col):
    v = s[col].astype(str).str.strip()
    return v.replace({"None":np.nan,"nan":np.nan,"":np.nan})

strat = clean("STRAT")
for n in (1,2,3):
    grp = strat.str[:n]
    print(f"STRAT 前 {n} 位: 唯一 {grp.nunique()}", flush=True)

litho = clean("ROCK_LITHO")
print(f"ROCK_LITHO: 唯一 {litho.nunique()}", flush=True)

def encode(series, top=None):
    v = series.copy()
    if top:
        keep = v.value_counts().head(top).index
        v = v.where(v.isin(keep), "OTHER")
    c, u = pd.factorize(v, use_na_sentinel=True)
    a = c[msk].astype(np.float32); a[a<0]=np.nan
    return a, len(u)

def make(): return HistGradientBoostingClassifier(learning_rate=0.06, max_iter=200, max_leaf_nodes=31,
    min_samples_leaf=40, l2_regularization=1.0, class_weight="balanced", random_state=42)

def cv(Xd, cat_idx, tag):
    oof=np.zeros(len(y))
    for tr,te in GroupKFold(n_splits=5).split(Xd,y,g):
        m = HistGradientBoostingClassifier(learning_rate=0.06, max_iter=200, max_leaf_nodes=31,
            min_samples_leaf=40, l2_regularization=1.0, class_weight="balanced", random_state=42,
            categorical_features=cat_idx if cat_idx else None)
        m.fit(Xd[tr],y[tr]); oof[te]=m.predict_proba(Xd[te])[:,1]
    auc=roc_auc_score(y,oof); o=np.argsort(-oof); k=int(len(y)*0.10)
    print(f"  {tag:<30} AUC {auc:.3f}  10%捕获 {y[o[:k]].sum()/y.sum()*100:5.1f}%", flush=True)
    return auc

print("\n=== 对照 ===", flush=True)
a = cv(Xbase, None, "仅地球化学 60")

st1, n1 = encode(strat.str[:2], top=120)
X2 = np.column_stack([Xbase, st1])
b = cv(X2, [Xbase.shape[1]], f"地球化学 + STRAT(前2位,{n1}类)")

li, nl = encode(litho, top=60)
X3 = np.column_stack([X2, li])
c = cv(X3, [Xbase.shape[1], Xbase.shape[1]+1], f"+ ROCK_LITHO({nl}类)")

print(f"\nSTRAT 增益:      {b-a:+.3f} AUC", flush=True)
print(f"+ ROCK_LITHO:    {c-a:+.3f} AUC", flush=True)