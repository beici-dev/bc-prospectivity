# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
import pathlib
ROOT = pathlib.Path(r"<local-path>")
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split

X = pd.read_parquet(ROOT/"out"/"features2.parquet")
bc = pd.read_parquet(ROOT/"data"/"litho.parquet")
bc = bc[bc.TYPE2.isin(["STRM","LAKE"])].dropna(subset=["LAT","LONG"]).reset_index(drop=True)
COLS = [c for c in X.columns if not c.startswith("R_")]
Xa = X[COLS].to_numpy(np.float32)
lat, lon = bc.LAT.to_numpy(), bc.LONG.to_numpy()
print(f"BC: {len(bc):,} 样本, {len(COLS)} 个元素", flush=True)

cells = (np.floor(lat/1).astype(int).astype(str)+"_"+np.floor(lon/1).astype(int).astype(str))
s = pd.Series(cells)
top = s.value_counts().head(25).index
m = np.isin(cells, top)
Xm, cm = Xa[m], cells[m]
Xtr, Xte, ctr, cte = train_test_split(Xm, cm, test_size=0.3, random_state=0, stratify=cm)
mod = HistGradientBoostingClassifier(learning_rate=0.1, max_iter=120, max_leaf_nodes=31,
                                     min_samples_leaf=30, random_state=42)
mod.fit(Xtr, ctr)
acc = (mod.predict(Xte) == cte).mean()
chance = 1/len(top)
print(f"  格子数 {len(top)}  样本 {len(Xm):,}", flush=True)
print(f"  位置可判别性: 准确率 {acc:.3f}  随机 {chance:.3f}  超出 {acc/chance:.1f}×", flush=True)
print(f"\nBC 虚高 +0.050（无坐标特征）", flush=True)

pd.DataFrame([{
    "dataset": "British Columbia",
    "acc": acc,
    "chance": chance,
    "ratio": acc/chance,
    "grid_deg": 1.0,
    "n_samples": int(len(Xm)),
    "n_cells": int(len(top)),
    "features": "60 stream-sediment elements, no coordinates",
}]).to_csv(ROOT/"out"/"locatability_bc.csv", index=False, encoding="utf-8-sig")
print("已存 out/locatability_bc.csv", flush=True)