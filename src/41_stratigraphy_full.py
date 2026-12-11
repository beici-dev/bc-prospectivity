# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
import sys
import pathlib
ROOT = pathlib.Path(r"<local-path>")
(ROOT/"out").mkdir(exist_ok=True)
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

X  = pd.read_parquet(ROOT/"out"/"features2.parquet")
ct = pd.read_parquet(ROOT/"data"/"catchment.parquet")
df = pd.read_parquet(ROOT/"data"/"litho.parquet")
sd = pd.read_parquet(ROOT/"data"/"samples_dist.parquet")
s  = df.merge(sd[["MASTERID","dist_por_km"]], on="MASTERID", how="inner").merge(
        ct[["MASTERID","downstream"]], on="MASTERID", how="left")
d  = s.dist_por_km.to_numpy(); dn = s.downstream.fillna(False).to_numpy()
la, lo = s.LAT.to_numpy(), s.LONG.to_numpy()
COLS = [c for c in X.columns if not c.startswith("R_")]
Xa = X[COLS].to_numpy(dtype=np.float32)

POS = dn & (d<=5); NEG = (d>=10)&(~dn)
keep = POS|NEG
y = POS[keep].astype(int)
Xk = Xa[keep]; laK, loK = la[keep], lo[keep]
blk = (np.floor(laK).astype(int).astype(str)+"_"+np.floor(loK).astype(int).astype(str))

def clean(col):
    v = s[col].astype(str).str.strip()
    return v.replace({"None":np.nan,"nan":np.nan,"":np.nan})

strat_full = clean("STRAT")[keep].to_numpy()
strat_2    = pd.Series(strat_full).str[:2].to_numpy()
rock       = clean("ROCK_LITHO")[keep].to_numpy()
print(f"评估集 {len(y):,}", flush=True)
print(f"STRAT 完整唯一值 {pd.Series(strat_full).nunique()}，前两位 {pd.Series(strat_2).nunique()}", flush=True)
print(f"ROCK_LITHO 唯一值 {pd.Series(rock).nunique()}，缺失 {pd.isna(rock).sum():,}", flush=True)

def make():
    return HistGradientBoostingClassifier(learning_rate=0.06, max_iter=200, max_leaf_nodes=31,
        min_samples_leaf=40, l2_regularization=1.0, class_weight="balanced", random_state=42)

def capture(yy, sc, frac=0.10):
    o=np.argsort(-sc); k=int(len(yy)*frac); return float(yy[o[:k]].sum()/yy.sum())

def target_encode(tr_codes, tr_y, te_codes, m=20):
    """折内目标编码：用训练折的均值，向全局均值收缩（m 为平滑强度）"""
    prior = tr_y.mean()
    g = pd.DataFrame({"c": tr_codes, "y": tr_y}).groupby("c")["y"].agg(["mean","count"])
    smoothed = (g["mean"]*g["count"] + prior*m) / (g["count"] + m)
    return pd.Series(te_codes).map(smoothed).fillna(prior).to_numpy()

def run(extra=None, tag=""):
    oof = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=5).split(Xk, y, blk):
        Xtr = Xk[tr]; Xte = Xk[te]
        if extra == "strat2":
            codes = pd.factorize(strat_2, use_na_sentinel=True)[0].astype(np.float32)
            codes[codes<0]=np.nan
            Xtr = np.column_stack([Xtr, codes[tr]]); Xte = np.column_stack([Xte, codes[te]])
            cat = [Xk.shape[1]]
        elif extra == "strat_te":
            e_tr = target_encode(strat_full[tr], y[tr], strat_full[tr])
            e_te = target_encode(strat_full[tr], y[tr], strat_full[te])
            Xtr = np.column_stack([Xtr, e_tr]); Xte = np.column_stack([Xte, e_te])
            cat = None
        elif extra == "strat_te_rock":
            e_tr = target_encode(strat_full[tr], y[tr], strat_full[tr])
            e_te = target_encode(strat_full[tr], y[tr], strat_full[te])
            r_tr = target_encode(rock[tr], y[tr], rock[tr])
            r_te = target_encode(rock[tr], y[tr], rock[te])
            Xtr = np.column_stack([Xtr, e_tr, r_tr]); Xte = np.column_stack([Xte, e_te, r_te])
            cat = None
        else:
            cat = None
        m = HistGradientBoostingClassifier(learning_rate=0.06, max_iter=200, max_leaf_nodes=31,
            min_samples_leaf=40, l2_regularization=1.0, class_weight="balanced", random_state=42,
            categorical_features=cat)
        m.fit(Xtr, y[tr]); oof[te] = m.predict_proba(Xte)[:,1]
    a = roc_auc_score(y, oof); c = capture(y, oof)
    print(f"  {tag:<34} AUC {a:.3f}   10%捕获 {c*100:5.1f}%", flush=True)
    return a, c

print("\n=== 地层特征：从粗到细 ===", flush=True)
rows=[]
for extra, tag in [(None,"无地质特征"), ("strat2","STRAT 前两位（121 类）"),
                   ("strat_te","STRAT 全 814 类（折内目标编码）"),
                   ("strat_te_rock","全 STRAT + ROCK_LITHO（目标编码）")]:
    a,c = run(extra, tag); rows.append({"config":tag,"auc":a,"cap10":c})
pd.DataFrame(rows).to_csv(ROOT/"out"/"strat_full.csv", index=False, encoding="utf-8-sig")
print("\n已存 out/strat_full.csv", flush=True)