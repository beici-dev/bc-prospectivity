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
    white = rng.normal(size=(n_side, n_side))
    k = int(max(1, round(corr_len)))
    ax = np.arange(-3*k, 3*k+1); X, Y = np.meshgrid(ax, ax)
    R = np.sqrt(X**2 + Y**2); kern = np.exp(-R/max(corr_len,1e-6)); kern /= kern.sum()
    Z = np.real(np.fft.ifft2(np.fft.fft2(white) * np.fft.fft2(kern, s=white.shape)))
    return (Z - Z.mean())/Z.std()

def make(n_side, corr_len, w_unobs, rng):
    """w_unobs = 未观测空间混杂的权重（不进特征矩阵）"""
    Zun = grf(n_side, rng, corr_len)                    # 未观测混杂
    # 特征：与 Zun 部分相关的空间场（模型能间接嗅到一点）+ 纯噪声
    F0 = 0.7*Zun + 0.7*grf(n_side, rng, corr_len)
    F1 = grf(n_side, rng, corr_len)
    F2 = grf(n_side, rng, corr_len)
    N = [rng.normal(size=(n_side,n_side)) for _ in range(3)]
    X = np.stack([F0,F1,F2]+N, axis=-1).reshape(-1,6)
    logit = 1.0*X[:,0] + 0.6*X[:,1] + w_unobs*Zun.ravel() - 1.0
    p = 1/(1+np.exp(-logit))
    y = rng.binomial(1,p)
    yy,xx = np.mgrid[0:n_side,0:n_side]
    coords = np.column_stack([xx.ravel(), yy.ravel()])
    return X, y, coords, logit

def model():
    return HistGradientBoostingClassifier(learning_rate=0.1,max_iter=120,max_leaf_nodes=31,
        min_samples_leaf=30,l2_regularization=1.0,random_state=42)

print("=== 未观测空间混杂 vs 虚高 ===", flush=True)
print(f"{'w_未观测':>10}{'真值AUC':>9}{'随机CV':>9}{'偏差':>8}{'块=程':>8}{'块=2程':>8}{'块=4程':>8}", flush=True)
rows=[]
for w in (0.0, 0.5, 1.0, 2.0):
    rng = np.random.default_rng(int(w*100)+5)
    corr_len = 10.0
    X,y,coords,logit = make(120, corr_len, w, rng)
    # 真值：大样本独立生成
    Xb,yb,_,logitb = make(400, corr_len, w, np.random.default_rng(int(w*100)+99))
    truth = roc_auc_score(yb, logitb)     # 用真实 logit 作为得分
    o=np.zeros(len(y))
    for tr,te in StratifiedKFold(5,shuffle=True,random_state=0).split(X,y):
        m=model(); m.fit(X[tr],y[tr]); o[te]=m.predict_proba(X[te])[:,1]
    a_rand = roc_auc_score(y,o)
    res={}
    for mult in (1,2,4):
        bs=max(1,int(round(corr_len*mult)))
        blk=((coords[:,0]//bs).astype(int).astype(str)+"_"+(coords[:,1]//bs).astype(int).astype(str))
        if len(np.unique(blk))<5: res[mult]=np.nan; continue
        oo=np.zeros(len(y))
        for tr,te in GroupKFold(5).split(X,y,blk):
            m=model(); m.fit(X[tr],y[tr]); oo[te]=m.predict_proba(X[te])[:,1]
        res[mult]=roc_auc_score(y,oo)
    print(f"{w:>10.1f}{truth:>9.3f}{a_rand:>9.3f}{a_rand-truth:>+8.3f}{res[1]:>8.3f}{res[2]:>8.3f}{res[4]:>8.3f}", flush=True)
    rows.append({"w_unobserved":w,"true_auc":truth,"random_cv":a_rand,"bias":a_rand-truth,
                 "block1x":res[1],"block2x":res[2],"block4x":res[4]})
pd.DataFrame(rows).to_csv(ROOT/"out"/"simulation_confounded.csv", index=False, encoding="utf-8-sig")
print("\n已存 out/simulation_confounded.csv", flush=True)