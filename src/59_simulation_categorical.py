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

def run(n_side, n_cat, seed, corr):
    rng=np.random.default_rng(seed)
    # 平滑的未观测场（决定标签的成片倾向）
    ax=np.arange(-3*corr,3*corr+1); GX,GY=np.meshgrid(ax,ax)
    kern=np.exp(-np.sqrt(GX**2+GY**2)/corr); kern/=kern.sum()
    Zu=np.real(np.fft.ifft2(np.fft.fft2(rng.normal(size=(n_side,n_side)))*np.fft.fft2(kern,s=(n_side,n_side))))
    Zu=(Zu-Zu.mean())/Zu.std()
    # 离散「土壤类型」特征：每个都是成片的空间分区（整数类别）
    cats=[]
    for k in range(n_cat):
        Z=np.real(np.fft.ifft2(np.fft.fft2(rng.normal(size=(n_side,n_side)))*np.fft.fft2(kern,s=(n_side,n_side))))
        q=np.quantile(Z, [0.25,0.5,0.75])
        cats.append(np.digitize(Z, q))     # 0..3 四类
    CAT=np.stack(cats, axis=-1).reshape(-1, n_cat).astype(np.float32)
    y = rng.binomial(1, 1/(1+np.exp(-(0.5*CAT[:,0] + 1.0*Zu.ravel() - 1.0))))
    yy,xx=np.mgrid[0:n_side,0:n_side]; coords=np.column_stack([xx.ravel(),yy.ravel()])
    o=np.zeros(len(y))
    for tr,te in StratifiedKFold(5,shuffle=True,random_state=0).split(CAT,y):
        m=model(); m.fit(CAT[tr],y[tr]); o[te]=m.predict_proba(CAT[te])[:,1]
    ar=roc_auc_score(y,o)
    out={}
    for mult in (1,2):
        bs=max(1,int(round(corr*mult)))
        blk=((coords[:,0]//bs).astype(int).astype(str)+"_"+(coords[:,1]//bs).astype(int).astype(str))
        if len(np.unique(blk))<5: out[mult]=np.nan; continue
        oo=np.zeros(len(y))
        for tr,te in GroupKFold(5).split(CAT,y,blk):
            m=model(); m.fit(CAT[tr],y[tr]); oo[te]=m.predict_proba(CAT[te])[:,1]
        out[mult]=roc_auc_score(y,oo)
    return ar, out[1], out[2]

print("=== 离散（类别型）空间特征 ===", flush=True)
print(f"{'类别特征数':>10}{'随机CV':>9}{'块=程':>8}{'块=2程':>8}{'虚高':>9}", flush=True)
rows=[]
for nc in (5, 20, 45):
    a,b,c = run(160, nc, seed=nc, corr=25)
    print(f"{nc:>10}{a:>9.3f}{b:>8.3f}{c:>8.3f}{a-b:>+9.3f}", flush=True)
    rows.append({"n_cat":nc,"random":a,"block1x":b,"block2x":c,"gap":a-b})
pd.DataFrame(rows).to_csv(ROOT/"out"/"simulation_categorical.csv", index=False, encoding="utf-8-sig")
print("\n已存 out/simulation_categorical.csv", flush=True)