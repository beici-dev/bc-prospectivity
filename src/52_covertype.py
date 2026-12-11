# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
import sys
import pathlib
ROOT = pathlib.Path(r"<local-path>")
(ROOT/"out").mkdir(exist_ok=True)
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score

src = ROOT/"data"/"covertype"/"covtype.data.gz"
df = pd.read_csv(src, header=None, compression="gzip")
COLS = ["Elevation","Aspect","Slope","HDist_Hydro","VDist_Hydro","HDist_Road",
        "Hillshade_9am","Hillshade_noon","Hillshade_3pm","HDist_Fire"]
df.columns = COLS + [f"Wild_{i}" for i in range(1,5)] + [f"Soil_{i}" for i in range(1,41)] + ["Cover"]

QUANT = COLS
SOIL  = [f"Soil_{i}" for i in range(1,41)]
WILD  = [f"Wild_{i}" for i in range(1,5)]

y = (df.Cover == 1).astype(int).to_numpy()      # Spruce/Fir
X = df[QUANT + SOIL].to_numpy(np.float32)        # 荒野区哑变量排除：那是区域标识
wild = df[WILD].to_numpy().argmax(1) + 1
row = np.arange(len(df))
print(f"样本 {len(y):,}  正类 {y.sum():,} ({y.mean()*100:.1f}%)  特征 {X.shape[1]}", flush=True)

def make():
    return HistGradientBoostingClassifier(learning_rate=0.1, max_iter=150, max_leaf_nodes=31,
        min_samples_leaf=50, l2_regularization=1.0, random_state=42)

def cv_score(Xm, yv, folds):
    oof = np.zeros(len(yv))
    for tr, te in folds:
        m = make(); m.fit(Xm[tr], yv[tr]); oof[te] = m.predict_proba(Xm[te])[:,1]
    return roc_auc_score(yv, oof), average_precision_score(yv, oof), oof

BLOCK = 5000
blk = (row // BLOCK).astype(int)
print(f"空间块: {len(np.unique(blk))} 个（每块 {BLOCK} 行，行序空间连续）", flush=True)

print("\n=== 1. 评估虚高：随机 vs 空间块 ===", flush=True)
auc_r, ap_r, _ = cv_score(X, y, StratifiedKFold(5, shuffle=True, random_state=0).split(X, y))
from sklearn.model_selection import GroupKFold
auc_s, ap_s, oof_s = cv_score(X, y, GroupKFold(5).split(X, y, blk))
print(f"  随机 5 折      AUC {auc_r:.4f}   PR-AUC {ap_r:.4f}", flush=True)
print(f"  空间块 5 折    AUC {auc_s:.4f}   PR-AUC {ap_s:.4f}", flush=True)
print(f"  虚高           {auc_r-auc_s:+.4f} AUC", flush=True)

print("\n=== 2. 留出虚高：跨荒野区 ===", flush=True)
print(f"  {'训练区':<14}{'测试区':>7}{'测试正类':>10}{'AUC':>9}{'PR-AUC':>9}{'PR基线':>9}", flush=True)
rows=[]
for tr_w in (1,3):
    for te_w in (1,2,3,4):
        if te_w == tr_w: continue
        tr = wild == tr_w; te = wild == te_w
        if te.sum() < 5000 or y[te].sum() < 200: continue
        m = make(); m.fit(X[tr], y[tr])
        s = m.predict_proba(X[te])[:,1]
        a = roc_auc_score(y[te], s); p = average_precision_score(y[te], s)
        print(f"  Wild{tr_w} 训练{'':<5}{te_w:>7}{int(y[te].sum()):>10}{a:>9.4f}{p:>9.4f}{y[te].mean():>9.4f}", flush=True)
        rows.append({"train":f"Wild{tr_w}","test":f"Wild{te_w}","auc":a,"pr":p,
                     "n_pos":int(y[te].sum()),"n_test":int(len(te)),
                     "base_rate":float(y[te].mean())})
pd.DataFrame(rows).to_csv(ROOT/"out"/"covertype_transfer.csv", index=False, encoding="utf-8-sig")

print("\n=== 3. 特征虚高：去掉特征组 ===", flush=True)
base_auc, _, _ = cv_score(X, y, GroupKFold(5).split(X, y, blk))
print(f"  全部 {X.shape[1]} 列{'':<18} AUC {base_auc:.4f}", flush=True)
for name, cols in [("仅 10 个定量", QUANT), ("仅 40 个土壤类型", SOIL)]:
    idx = [ (QUANT+SOIL).index(c) for c in cols ]
    a, _, _ = cv_score(X[:, idx], y, GroupKFold(5).split(X, y, blk))
    print(f"  {name:<24} AUC {a:.4f}   ({a-base_auc:+.4f})", flush=True)
# 去掉 hillshade
hs = [c for c in QUANT if c.startswith("Hillshade")]
idx = [ (QUANT+SOIL).index(c) for c in QUANT+SOIL if c not in hs ]
a, _, _ = cv_score(X[:, idx], y, GroupKFold(5).split(X, y, blk))
print(f"  {'去掉 3 个 hillshade':<24} AUC {a:.4f}   ({a-base_auc:+.4f})", flush=True)

np.save(ROOT/"out"/"covertype_oof_spatial.npy", oof_s)
np.save(ROOT/"out"/"covertype_blocks.npy", blk)
np.save(ROOT/"out"/"covertype_wild.npy", wild)
print("\n已存 out/covertype_*.npy", flush=True)