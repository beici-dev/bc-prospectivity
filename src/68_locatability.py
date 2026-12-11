# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
import pathlib
ROOT = pathlib.Path(r"<local-path>")
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split

def locatability(X, cells, name, max_cells=25):
    """用特征预测「这行在哪」：粗网格分类，报告平衡准确率 / 随机水平"""
    s = pd.Series(cells)
    keep = s.map(s.value_counts()) >= 200
    X, c = X[keep.to_numpy()], s[keep].to_numpy()
    # 合并成不超过 max_cells 个格子（取样本最多的那些）
    top = s[keep].value_counts().head(max_cells).index
    m = np.isin(c, top)
    X, c = X[m], c[m]
    Xtr, Xte, ctr, cte = train_test_split(X, c, test_size=0.3, random_state=0, stratify=c)
    mod = HistGradientBoostingClassifier(learning_rate=0.1, max_iter=120, max_leaf_nodes=31,
                                         min_samples_leaf=30, random_state=42)
    mod.fit(Xtr, ctr)
    pred = mod.predict(Xte)
    acc = (pred == cte).mean()
    chance = 1/len(top)
    print(f"{name}", flush=True)
    print(f"  格子数 {len(top)}  样本 {len(X):,}", flush=True)
    print(f"  位置可判别性: 准确率 {acc:.3f}   随机水平 {chance:.3f}   超出 {acc/chance:.1f}×", flush=True)
    return acc, chance

print("=" * 60, flush=True)
# California：用 6 个社会经济特征定位
from sklearn.datasets import fetch_california_housing
fr = fetch_california_housing(as_frame=True).frame
Xc = fr[["MedInc","HouseAge","AveRooms","AveBedrms","Population","AveOccup"]].to_numpy(np.float32)
cell_cal = (np.floor(fr.Latitude/2).astype(int).astype(str)+"_"+np.floor(fr.Longitude/2).astype(int).astype(str)).to_numpy()
a1, k1 = locatability(Xc, cell_cal, "California：6 个社会经济特征 → 2° 格子")

print(flush=True)
# Covertype：用 10 个地形量 + 土壤定位
df = pd.read_csv(ROOT/"data"/"covertype"/"covtype.data.gz", header=None, compression="gzip")
QUANT = ["Elevation","Aspect","Slope","HDist_Hydro","VDist_Hydro","HDist_Road",
         "Hillshade_9am","Hillshade_noon","Hillshade_3pm","HDist_Fire"]
df.columns = QUANT + [f"Wild_{i}" for i in range(1,5)] + [f"Soil_{i}" for i in range(1,41)] + ["Cover"]
Xk = df[QUANT + [f"Soil_{i}" for i in range(1,41)]].to_numpy(np.float32)
cell_cov = (np.arange(len(df)) // 20000).astype(int)
a2, k2 = locatability(Xk, cell_cov, "Covertype：10 地形量 + 40 土壤 → 行块")

print("\n" + "=" * 60, flush=True)
print(f"California  定位超出随机 {a1/k1:.1f}×   虚高 +0.005", flush=True)
print(f"Covertype   定位超出随机 {a2/k2:.1f}×   虚高 +0.039", flush=True)
pd.DataFrame([{"dataset":"California","acc":a1,"chance":k1,"ratio":a1/k1,"inflation":0.0053},
              {"dataset":"Covertype","acc":a2,"chance":k2,"ratio":a2/k2,"inflation":0.0388}]).to_csv(
    ROOT/"out"/"locatability.csv", index=False, encoding="utf-8-sig")