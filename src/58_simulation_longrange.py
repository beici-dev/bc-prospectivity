# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
import sys
import pathlib
ROOT = pathlib.Path(r"<local-path>")
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, GroupKFold
from sklearn.metrics import roc_auc_score

def grf(n_side, rng, corr_len):
    white=np.random.normal(size=(n_side,n_side)) if rng is None else rng.normal(size=(n_side,n_side))
    k=int(max(1,round(corr_len))); ax=np.arange(-3*k,3*k+1); X,Y=np.meshgrid(ax,ax)
    R=np.sqrt(X**2+Y**2); kern=np.exp(-R/max(corr_len,1e-6)); kern/=kern.sum()
    Z=np.real(np.fft.ifft2(np.fft.fft2(white)*np.fft.fft2(kern, s=white.shape)))
    return (Z-Z.mean())/Z.std()

def model():
    return HistGradientBoostingClassifier(learning_rate=0.1,max_iter=120,max_leaf_nodes=31,
        min_samples_leaf=30,l2_regularization=1.0,random_state=42)

print("=== 长程空间结构（程/边长 = 0.25，接近 BC）===", flush=True)
print(f"{'边长':>6}{'自相关程':>10}{'样本':>8}{'随机CV':>9}{'块=程/2':>9}{'块=程':>8}{'块=2程':>8}", flush=True)
rows=[]
for n_side, corr in [(240, 60), (240, 30)]:
    rng=np.random.default_rng(n_side+int(corr))
    Zu = grf(n_side, rng, corr)
    F0 = 0.7*Zu + 0.7*grf(n_side, rng, corr)
    F1 = grf(n_side, rng, corr)
    F2 = grf(n_side, rng, corr)
    X = np.stack([F0,F1,F2], axis=-1).reshape(-1,3)
    logit = 1.0*X[:,0] + 0.6*X[:,1] + 1.0*Zu.ravel() - 1.0
    y = rng.binomial(1, 1/(1+np.exp(-logit)))
    yy,xx = np.mgrid[0:n_side,0:n_side]; coords=np.column_stack([xx.ravel(),yy.ravel()])
    o=np.zeros(len(y))
    for tr,te in StratifiedKFold(5,shuffle=True,random_state=0).split(X,y):
        m=model(); m.fit(X[tr],y[tr]); o[te]=m.predict_proba(X[te])[:,1]
    ar=roc_auc_score(y,o)
    res={}
    for mult in (0.5,1,2):
        bs=max(1,int(round(corr*mult)))
        blk=((coords[:,0]//bs).astype(int).astype(str)+"_"+(coords[:,1]//bs).astype(int).astype(str))
        if len(np.unique(blk))<5: res[mult]=np.nan; continue
        oo=np.zeros(len(y))
        for tr,te in GroupKFold(5).split(X,y,blk):
            m=model(); m.fit(X[tr],y[tr]); oo[te]=m.predict_proba(X[te])[:,1]
        res[mult]=roc_auc_score(y,oo)
    print(f"{n_side:>6}{corr:>10}{len(y):>8}{ar:>9.3f}{res[0.5]:>9.3f}{res[1]:>8.3f}{res[2]:>8.3f}", flush=True)
    rows.append({"n_side":n_side,"corr_len":corr,"n":len(y),"random":ar,
                 "b_half":res[0.5],"b_1x":res[1],"b_2x":res[2]})
pd.DataFrame(rows).to_csv(ROOT/"out"/"simulation_longrange.csv", index=False, encoding="utf-8-sig")
print("\n已存 out/simulation_longrange.csv", flush=True)