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
y = (df.Cover==1).astype(int).to_numpy()
X = df[COLS+[f"Soil_{i}" for i in range(1,41)]].to_numpy(np.float32)
n = len(y)
def model():
    return HistGradientBoostingClassifier(learning_rate=0.1,max_iter=150,max_leaf_nodes=31,
        min_samples_leaf=50,l2_regularization=1.0,random_state=42)

o_rand=np.zeros(n)
for tr,te in StratifiedKFold(5,shuffle=True,random_state=0).split(X,y):
    m=model(); m.fit(X[tr],y[tr]); o_rand[te]=m.predict_proba(X[te])[:,1]
ar=roc_auc_score(y,o_rand)
print(f"随机 CV {ar:.4f}", flush=True)

print("\n=== 虚高区间（块 bootstrap）===", flush=True)
for bs in (5000, 50000):
    blk=(np.arange(n)//bs).astype(int)
    o=np.zeros(n)
    for tr,te in GroupKFold(5).split(X,y,blk):
        m=model(); m.fit(X[tr],y[tr]); o[te]=m.predict_proba(X[te])[:,1]
    a=roc_auc_score(y,o)
    rng=np.random.default_rng(0); ub=np.unique(blk)
    if len(ub) < 8:
        print(f"  块 {bs:>6}: {a:.4f}  虚高 {ar-a:+.4f}  (块数 {len(ub)}，bootstrap 不可靠)", flush=True)
        continue
    diffs=[]
    for _ in range(200):
        pick=rng.choice(ub,size=len(ub),replace=True)
        idx=np.concatenate([np.where(blk==b)[0] for b in pick])
        yy=y[idx]
        if yy.sum()<50 or (~yy.astype(bool)).sum()<50: continue
        diffs.append(roc_auc_score(yy,o_rand[idx])-roc_auc_score(yy,o[idx]))
    d=np.array(diffs)
    print(f"  块 {bs:>6}: {a:.4f}  虚高 {ar-a:+.4f}  95% CI [{np.percentile(d,2.5):+.4f}, {np.percentile(d,97.5):+.4f}]", flush=True)