# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
import sys
import pathlib
ROOT = pathlib.Path(r"<local-path>")
(ROOT/"out").mkdir(exist_ok=True)
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, GroupKFold
from sklearn.metrics import roc_auc_score

rng_global = np.random.default_rng(0)

def grf(n_side, rng, corr_len):
    """高斯随机场：指数型协方差，用 FFT 卷积近似"""
    white = rng.normal(size=(n_side, n_side))
    k = int(max(1, round(corr_len)))
    ax = np.arange(-3*k, 3*k+1)
    X, Y = np.meshgrid(ax, ax)
    R = np.sqrt(X**2 + Y**2)
    kern = np.exp(-R/ max(corr_len,1e-6))
    kern /= kern.sum()
    Z = np.real(np.fft.ifft2(np.fft.fft2(white) * np.fft.fft2(kern, s=white.shape)))
    Z = (Z - Z.mean())/Z.std()
    return Z

def make_data(n_side, corr_len, rng, n_feat_spatial=3, n_feat_noise=3):
    Zs = [grf(n_side, rng, corr_len) for _ in range(n_feat_spatial)]
    feats = [z + 0.5*rng.normal(size=z.shape)/1.0 for z in Zs]
    feats += [rng.normal(size=(n_side,n_side)) for _ in range(n_feat_noise)]
    X = np.stack(feats, axis=-1).reshape(-1, len(feats))
    # 真值：logit = 1.2*F0 + 0.8*F1（已知）
    logit = 1.2*X[:,0] + 0.8*X[:,1] - 1.0
    p = 1/(1+np.exp(-logit))
    y = rng.binomial(1, p)
    yy, xx = np.mgrid[0:n_side, 0:n_side]
    coords = np.column_stack([xx.ravel(), yy.ravel()])
    return X, y, coords, p

def model():
    return HistGradientBoostingClassifier(learning_rate=0.1, max_iter=120, max_leaf_nodes=31,
        min_samples_leaf=30, l2_regularization=1.0, random_state=42)

def true_auc(corr_len, n_side=400, rng=None):
    """大样本下的真值 AUC（用同一生成过程，样本量远大于训练集）"""
    X, y, _, _ = make_data(n_side, corr_len, rng, )
    s = 1.2*X[:,0] + 0.8*X[:,1]          # 真实得分
    return roc_auc_score(y, s)

print("=== 有真值的模拟 ===", flush=True)
print(f"{'自相关程':>10}{'真值 AUC':>10}{'随机 CV':>10}{'随机-真值':>11}{'块=程':>10}{'块=3程':>10}", flush=True)
rows=[]
for corr_len in (2.0, 5.0, 10.0, 20.0):
    rng = np.random.default_rng(int(corr_len*10))
    X, y, coords, p = make_data(120, corr_len, rng)
    ta = true_auc(corr_len, 400, np.random.default_rng(int(corr_len*10)+1))
    # 随机 CV
    o = np.zeros(len(y))
    for tr,te in StratifiedKFold(5,shuffle=True,random_state=0).split(X,y):
        m=model(); m.fit(X[tr],y[tr]); o[te]=m.predict_proba(X[te])[:,1]
    a_rand = roc_auc_score(y,o)
    # 块 CV：块边长 = 自相关程 与 3 倍程
    res={}
    for mult,tag in [(1,"b1"),(3,"b3")]:
        bs = max(1, int(round(corr_len*mult)))
        blk = ((coords[:,0]//bs).astype(int).astype(str)+"_"+(coords[:,1]//bs).astype(int).astype(str))
        nb = len(np.unique(blk))
        if nb < 5: res[tag]=np.nan; continue
        oo=np.zeros(len(y))
        for tr,te in GroupKFold(5).split(X,y,blk):
            m=model(); m.fit(X[tr],y[tr]); oo[te]=m.predict_proba(X[te])[:,1]
        res[tag]=roc_auc_score(y,oo)
    print(f"{corr_len:>10.0f}{ta:>10.3f}{a_rand:>10.3f}{a_rand-ta:>+11.3f}{res['b1']:>10.3f}{res['b3']:>10.3f}", flush=True)
    rows.append({"corr_len":corr_len,"true_auc":ta,"random_cv":a_rand,"bias_random":a_rand-ta,
                 "block_eq_range":res['b1'],"block_3x_range":res['b3']})
pd.DataFrame(rows).to_csv(ROOT/"out"/"simulation.csv", index=False, encoding="utf-8-sig")
print("\n已存 out/simulation.csv", flush=True)