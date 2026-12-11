# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
import sys
import pathlib
ROOT = pathlib.Path(r"<local-path>")
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, GroupKFold
from sklearn.metrics import roc_auc_score
from esda.moran import Moran
from libpysal.weights import W

df = pd.read_csv(ROOT/"data"/"covertype"/"covtype.data.gz", header=None, compression="gzip")
COLS = ["Elevation","Aspect","Slope","HDist_Hydro","VDist_Hydro","HDist_Road",
        "Hillshade_9am","Hillshade_noon","Hillshade_3pm","HDist_Fire"]
df.columns = COLS + [f"Wild_{i}" for i in range(1,5)] + [f"Soil_{i}" for i in range(1,41)] + ["Cover"]
y = (df.Cover == 1).astype(int).to_numpy()
X = df[COLS + [f"Soil_{i}" for i in range(1,41)]].to_numpy(np.float32)
n = len(y)

# ---- 相关图：目标变量沿行序的自相关 ----
print("=== Covertype 的相关图（行序当作空间邻近）===", flush=True)
sub_n = 60000
idx = np.arange(0, n, n//sub_n)[:sub_n]
ys = y[idx]
print(f"  抽样 {len(ys):,}", flush=True)
print(f"  {'行距':>8}{'Moran I':>10}", flush=True)
for lag in (1, 5, 20, 100, 500, 2000):
    # 一维邻接：i 与 i+lag
    nbrs = {i: [i+lag] for i in range(len(ys)-lag)}
    nbrs.update({i: [i-lag] for i in range(len(ys)-lag, len(ys))})
    nbrs = {i: [j for j in v if 0 <= j < len(ys)] for i, v in nbrs.items()}
    nbrs = {i: v for i, v in nbrs.items() if v}
    if len(nbrs) < 100: continue
    w = W(nbrs); w.transform = "r"
    mi = Moran(ys, w, permutations=99)
    print(f"  {lag:>8}{mi.I:>+10.3f}", flush=True)

def make():
    return HistGradientBoostingClassifier(learning_rate=0.1,max_iter=150,max_leaf_nodes=31,
        min_samples_leaf=50,l2_regularization=1.0,random_state=42)

print("\n=== 块大小敏感性 ===", flush=True)
print(f"  {'块大小':>9}{'块数':>7}{'随机 AUC':>11}{'空间 AUC':>11}{'虚高':>9}", flush=True)
rows=[]
o_rand=None
for bs in (1000, 2000, 5000, 10000, 20000, 50000):
    blk = (np.arange(n)//bs).astype(int)
    if len(np.unique(blk)) < 5: continue
    if o_rand is None:
        o_rand = np.zeros(n)
        for tr,te in StratifiedKFold(5,shuffle=True,random_state=0).split(X,y):
            m=make(); m.fit(X[tr],y[tr]); o_rand[te]=m.predict_proba(X[te])[:,1]
        ar = roc_auc_score(y,o_rand)
    o=np.zeros(n)
    for tr,te in GroupKFold(5).split(X,y,blk):
        m=make(); m.fit(X[tr],y[tr]); o[te]=m.predict_proba(X[te])[:,1]
    a=roc_auc_score(y,o)
    print(f"  {bs:>9}{len(np.unique(blk)):>7}{ar:>11.4f}{a:>11.4f}{ar-a:>+9.4f}", flush=True)
    rows.append({"block_rows":bs,"n_blocks":int(len(np.unique(blk))),"random":ar,"spatial":a,"gap":ar-a})
pd.DataFrame(rows).to_csv(ROOT/"out"/"covertype_block_sensitivity.csv", index=False, encoding="utf-8-sig")
print(f"\n  随机 AUC 固定为 {ar:.4f}（与其他块大小共用同一组 OOF）", flush=True)
print("已存 out/covertype_block_sensitivity.csv", flush=True)