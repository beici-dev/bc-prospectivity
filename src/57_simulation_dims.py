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
    white = rng.normal(size=(n_side,n_side))
    k=int(max(1,round(corr_len))); ax=np.arange(-3*k,3*k+1); X,Y=np.meshgrid(ax,ax)
    R=np.sqrt(X**2+Y**2); kern=np.exp(-R/max(corr_len,1e-6)); kern/=kern.sum()
    Z=np.real(np.fft.ifft2(np.fft.fft2(white)*np.fft.fft2(kern, s=white.shape)))
    return (Z-Z.mean())/Z.std()

def make(n_side, corr_len, n_feat, w_unobs, rng):
    Zun = grf(n_side, rng, corr_len)
    F = [0.5*Zun + 0.87*grf(n_side, rng, corr_len) for _ in range(n_feat)]
    X = np.stack(F, axis=-1).reshape(-1, n_feat)
    logit = 0.8*X[:,0] + 0.5*X[:,1] + w_unobs*Zun.ravel() - 1.0
    y = rng.binomial(1, 1/(1+np.exp(-logit)))
    yy,xx = np.mgrid[0:n_side,0:n_side]
    return X, y, np.column_stack([xx.ravel(), yy.ravel()])

def model():
    return HistGradientBoostingClassifier(learning_rate=0.1,max_iter=120,max_leaf_nodes=31,
        min_samples_leaf=30,l2_regularization=1.0,random_state=42)

print("=== 特征维度对虚高的影响（自相关程固定 10，未观测权重 1.0）===", flush=True)
print(f"{'特征数':>7}{'随机CV':>9}{'块=程':>8}{'块=2程':>8}{'虚高(随机-块1x)':>16}", flush=True)
rows=[]
for nf in (3, 10, 30, 60):
    rng = np.random.default_rng(nf)
    X,y,coords = make(120, 10.0, nf, 1.0, rng)
    o=np.zeros(len(y))
    for tr,te in StratifiedKFold(5,shuffle=True,random_state=0).split(X,y):
        m=model(); m.fit(X[tr],y[tr]); o[te]=m.predict_proba(X[te])[:,1]
    ar=roc_auc_score(y,o)
    res={}
    for mult in (1,2):
        bs=max(1,int(round(10.0*mult)))
        blk=((coords[:,0]//bs).astype(int).astype(str)+"_"+(coords[:,1]//bs).astype(int).astype(str))
        if len(np.unique(blk))<5: res[mult]=np.nan; continue
        oo=np.zeros(len(y))
        for tr,te in GroupKFold(5).split(X,y,blk):
            m=model(); m.fit(X[tr],y[tr]); oo[te]=m.predict_proba(X[te])[:,1]
        res[mult]=roc_auc_score(y,oo)
    print(f"{nf:>7}{ar:>9.3f}{res[1]:>8.3f}{res[2]:>8.3f}{ar-res[1]:>+16.3f}", flush=True)
    rows.append({"n_features":nf,"random":ar,"block1x":res[1],"block2x":res[2],"gap":ar-res[1]})
pd.DataFrame(rows).to_csv(ROOT/"out"/"simulation_dims.csv", index=False, encoding="utf-8-sig")
print("\n已存 out/simulation_dims.csv", flush=True)