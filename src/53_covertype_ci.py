# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
import sys
import pathlib
ROOT = pathlib.Path(r"<local-path>")
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, GroupKFold
from sklearn.metrics import roc_auc_score

df = pd.read_csv(ROOT/"data"/"covertype"/"covtype.data.gz", header=None, compression="gzip")
COLS = ["Elevation","Aspect","Slope","HDist_Hydro","VDist_Hydro","HDist_Road",
        "Hillshade_9am","Hillshade_noon","Hillshade_3pm","HDist_Fire"]
df.columns = COLS + [f"Wild_{i}" for i in range(1,5)] + [f"Soil_{i}" for i in range(1,41)] + ["Cover"]
y = (df.Cover == 1).astype(int).to_numpy()
X = df[COLS + [f"Soil_{i}" for i in range(1,41)]].to_numpy(np.float32)
blk = (np.arange(len(df))//5000).astype(int)

def make():
    return HistGradientBoostingClassifier(learning_rate=0.1,max_iter=150,max_leaf_nodes=31,
        min_samples_leaf=50,l2_regularization=1.0,random_state=42)
def oof(folds):
    o=np.zeros(len(y))
    for tr,te in folds:
        m=make(); m.fit(X[tr],y[tr]); o[te]=m.predict_proba(X[te])[:,1]
    return o
o_rand = oof(StratifiedKFold(5,shuffle=True,random_state=0).split(X,y))
o_spat = oof(GroupKFold(5).split(X,y,blk))
auc_r = roc_auc_score(y,o_rand); auc_s = roc_auc_score(y,o_spat)
print(f"随机 {auc_r:.4f}   空间块 {auc_s:.4f}   差 {auc_r-auc_s:+.4f}", flush=True)

# 块 bootstrap：同一组块上分别算两个 OOF 的 AUC
rng=np.random.default_rng(0); ub=np.unique(blk); diffs=[]; ar=[]; asp=[]
for _ in range(300):
    pick=rng.choice(ub,size=len(ub),replace=True)
    idx=np.concatenate([np.where(blk==b)[0] for b in pick])
    yy=y[idx]
    if yy.sum()<50 or (~yy.astype(bool)).sum()<50: continue
    a=roc_auc_score(yy,o_rand[idx]); b=roc_auc_score(yy,o_spat[idx])
    ar.append(a); asp.append(b); diffs.append(a-b)
print(f"\n随机 CV   AUC {auc_r:.4f}  95% CI [{np.percentile(ar,2.5):.4f}, {np.percentile(ar,97.5):.4f}]", flush=True)
print(f"空间块 CV AUC {auc_s:.4f}  95% CI [{np.percentile(asp,2.5):.4f}, {np.percentile(asp,97.5):.4f}]", flush=True)
print(f"虚高      {auc_r-auc_s:+.4f}  95% CI [{np.percentile(diffs,2.5):+.4f}, {np.percentile(diffs,97.5):+.4f}]", flush=True)
print(f"  虚高 > 0 的比例: {np.mean(np.array(diffs)>0)*100:.1f}%", flush=True)
pd.DataFrame({"random_auc":ar,"spatial_auc":asp,"gap":diffs}).to_csv(ROOT/"out"/"covertype_gap_ci.csv", index=False, encoding="utf-8-sig")
print("\n已存 out/covertype_gap_ci.csv", flush=True)