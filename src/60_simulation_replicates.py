# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
import sys
import pathlib
ROOT = pathlib.Path(r"<local-path>")
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, GroupKFold
from sklearn.metrics import roc_auc_score

def model():
    return HistGradientBoostingClassifier(learning_rate=0.1,max_iter=120,max_leaf_nodes=31,
        min_samples_leaf=30,l2_regularization=1.0,random_state=42)

def one(seed, n_cat, n_side=160, corr=25.0):
    rng=np.random.default_rng(seed)
    ax=np.arange(-3*int(corr),3*int(corr)+1); GX,GY=np.meshgrid(ax,ax)
    kern=np.exp(-np.sqrt(GX**2+GY**2)/corr); kern/=kern.sum()
    def smooth():
        Z=np.real(np.fft.ifft2(np.fft.fft2(rng.normal(size=(n_side,n_side)))*np.fft.fft2(kern,s=(n_side,n_side))))
        return (Z-Z.mean())/Z.std()
    Zu=smooth()
    cats=[]
    for _ in range(n_cat):
        Z=smooth(); cats.append(np.digitize(Z, [0.25,0.5,0.75]))
    X=np.stack(cats,axis=-1).reshape(-1,n_cat).astype(np.float32)
    y=rng.binomial(1, 1/(1+np.exp(-(0.5*X[:,0] + 1.0*Zu.ravel() - 1.0))))
    yy,xx=np.mgrid[0:n_side,0:n_side]; coords=np.column_stack([xx.ravel(),yy.ravel()])
    o=np.zeros(len(y))
    for tr,te in StratifiedKFold(5,shuffle=True,random_state=0).split(X,y):
        m=model(); m.fit(X[tr],y[tr]); o[te]=m.predict_proba(X[te])[:,1]
    ar=roc_auc_score(y,o)
    bs=int(round(corr))
    blk=((coords[:,0]//bs).astype(int).astype(str)+"_"+(coords[:,1]//bs).astype(int).astype(str))
    oo=np.zeros(len(y))
    for tr,te in GroupKFold(5).split(X,y,blk):
        m=model(); m.fit(X[tr],y[tr]); oo[te]=m.predict_proba(X[te])[:,1]
    return ar, roc_auc_score(y,oo)

print("=== 20 个随机种子下的稳定性 ===", flush=True)
print(f"{'类别特征数':>10}{'虚高均值':>10}{'标准差':>9}{'最小':>8}{'最大':>8}{'>0 的比例':>11}", flush=True)
rows=[]
for nc in (3, 5, 8, 20):
    gaps=[]
    for s in range(20):
        a,b = one(1000+s, nc)
        gaps.append(a-b)
    g=np.array(gaps)
    print(f"{nc:>10}{g.mean():>+10.3f}{g.std():>9.3f}{g.min():>+8.3f}{g.max():>+8.3f}{(g>0).mean()*100:>10.0f}%", flush=True)
    rows.append({"n_cat":nc,"mean_gap":g.mean(),"sd":g.std(),"min":g.min(),"max":g.max(),
                 "frac_positive":float((g>0).mean()),"n_seeds":20})
pd.DataFrame(rows).to_csv(ROOT/"out"/"simulation_replicates.csv", index=False, encoding="utf-8-sig")
print("\n已存 out/simulation_replicates.csv", flush=True)