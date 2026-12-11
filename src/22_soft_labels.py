# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
import sys, time
import pathlib
ROOT = pathlib.Path(__file__).resolve().parent.parent
import pandas as pd, numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

X  = pd.read_parquet(ROOT/"out"/"features2.parquet")
sd = pd.read_parquet(ROOT/"data"/"samples_dist.parquet")
df = pd.read_parquet(ROOT/"data"/"litho.parquet")
s  = df.merge(sd[["MASTERID","dist_por_km"]], on="MASTERID", how="inner")
d  = s.dist_por_km.to_numpy()
la, lo = s.LAT.to_numpy(), s.LONG.to_numpy()
COLS = [c for c in X.columns if not c.startswith("R_")]
Xall = X[COLS].to_numpy(dtype=np.float32)
N = len(s)
blk_all = (np.floor(la).astype(int).astype(str) + "_" + np.floor(lo).astype(int).astype(str))

ev = (d <= 2) | (d >= 10)
idx_ev = np.where(ev)[0]
y_ev = np.where(d <= 2, 1, 0)[ev].astype(int)
blk_ev = blk_all[ev]
ev_blocks = np.unique(blk_ev)

def make():
    return HistGradientBoostingClassifier(learning_rate=0.06, max_iter=200, max_leaf_nodes=31,
        min_samples_leaf=40, l2_regularization=1.0, class_weight="balanced", random_state=42)

def evaluate(tr_mask, y_full, w_full, tag):
    oof = np.zeros(int(ev.sum()))
    for k in range(5):
        test_blocks = set(ev_blocks[k::5])
        te = np.array([b in test_blocks for b in blk_ev])
        tr_in_ev = ~te
        # 关键修正：额外样本必须排除测试折所在区块
        extra = tr_mask & ~ev & ~np.isin(blk_all, list(test_blocks))
        Xtr = np.vstack([Xall[idx_ev[tr_in_ev]], Xall[extra]])
        ytr = np.concatenate([y_ev[tr_in_ev], y_full[extra]])
        wtr = np.concatenate([np.ones(tr_in_ev.sum()), w_full[extra]])
        m = make(); m.fit(Xtr, ytr, sample_weight=wtr)
        oof[te] = m.predict_proba(Xall[idx_ev[te]])[:,1]
    auc = roc_auc_score(y_ev, oof); o = np.argsort(-oof); kk = int(len(y_ev)*0.10)
    cap = y_ev[o[:kk]].sum()/y_ev.sum()
    print(f"  {tag:<30} AUC {auc:.3f}  10%捕获 {cap*100:5.1f}%", flush=True)
    return auc, cap, oof

yA = np.where(d <= 2, 1, 0); wA = np.ones(N)
aucA, capA, oA = evaluate(ev, yA, wA, "A 硬标签")

soft = (d <= 15) | (d >= 20)
yB = np.where(d <= 15, 1, 0); wB = np.where(d <= 15, np.exp(-d/3.0), 1.0)
aucB, capB, oB = evaluate(soft, yB, wB, "B 软标签（区块已排除）")

print(f"\n  修正后: {aucB-aucA:+.3f} AUC, {(capB-capA)*100:+.1f} 个百分点", flush=True)

def boot(o, n=400):
    rng = np.random.default_rng(11); u = np.unique(blk_ev)
    ib = {b: np.where(blk_ev==b)[0] for b in u}; out=[]
    for _ in range(n):
        pk = rng.choice(u, size=len(u), replace=True)
        i = np.concatenate([ib[b] for b in pk])
        if y_ev[i].sum() < 10 or y_ev[i].sum()==len(i): continue
        out.append(roc_auc_score(y_ev[i], o[i]))
    return np.array(out)
ba, bb = boot(oA), boot(oB)
print(f"  A 95% CI [{np.percentile(ba,2.5):.3f}, {np.percentile(ba,97.5):.3f}]", flush=True)
print(f"  B 95% CI [{np.percentile(bb,2.5):.3f}, {np.percentile(bb,97.5):.3f}]", flush=True)
print(f"  区间不重叠: {np.percentile(bb,2.5) > np.percentile(ba,97.5)}", flush=True)