# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
import sys
import pathlib
ROOT = pathlib.Path(r"<local-path>")
(ROOT/"out").mkdir(exist_ok=True)
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

X  = pd.read_parquet(ROOT/"out"/"features2.parquet")
ct = pd.read_parquet(ROOT/"data"/"catchment.parquet")
df = pd.read_parquet(ROOT/"data"/"litho.parquet")
sd = pd.read_parquet(ROOT/"data"/"samples_dist.parquet")
s  = df.merge(sd[["MASTERID","dist_por_km"]], on="MASTERID", how="inner").merge(
        ct[["MASTERID","downstream"]], on="MASTERID", how="left")
d  = s.dist_por_km.to_numpy()
dn = s.downstream.fillna(False).to_numpy()
la, lo = s.LAT.to_numpy(), s.LONG.to_numpy()
COLS = [c for c in X.columns if not c.startswith("R_")]
Xa = X[COLS].to_numpy(dtype=np.float32)
blk_all = (np.floor(la).astype(int).astype(str)+"_"+np.floor(lo).astype(int).astype(str))

# ---- 统一评估集：距矿床 <=2 km 为正，>=10 km 且不在下游 为负 ----
EV_POS = d <= 2
EV_NEG = (d >= 10) & (~dn)
ev = EV_POS | EV_NEG
y_ev = EV_POS[ev].astype(int)
idx_ev = np.where(ev)[0]
blk_ev = blk_all[ev]
print(f"统一评估集 {ev.sum():,}  正 {int(y_ev.sum()):,}", flush=True)

def make():
    return HistGradientBoostingClassifier(learning_rate=0.06, max_iter=200, max_leaf_nodes=31,
        min_samples_leaf=40, l2_regularization=1.0, class_weight="balanced", random_state=42)

def train_eval(pos, neg, tag):
    """用给定标签训练，在统一评估集上做 5 折空间 CV"""
    tr_region = pos | neg
    oof = np.zeros(len(y_ev))
    blocks = np.unique(blk_ev)
    for k in range(5):
        test_blocks = set(blocks[k::5])
        te = np.array([b in test_blocks for b in blk_ev])
        # 训练：标签区内、且不在测试块里的样点
        trm = tr_region & ~np.isin(blk_all, list(test_blocks))
        if y_ev[te].sum() < 20: continue
        m = make(); m.fit(Xa[trm], pos[trm].astype(int))
        oof[te] = m.predict_proba(Xa[idx_ev[te]])[:,1]
    auc = roc_auc_score(y_ev, oof); o=np.argsort(-oof); kk=int(len(y_ev)*0.10)
    cap = y_ev[o[:kk]].sum()/y_ev.sum()
    npos = int(pos.sum())
    print(f"  {tag:<34} 训练正 {npos:6d}  AUC {auc:.3f}  10%捕获 {cap*100:5.1f}%", flush=True)
    return auc, cap

print("\n=== 训练用不同标签，统一评估集上比较 ===", flush=True)
NEG = (d >= 10) & (~dn)
train_eval(d<=2,        NEG, "A 距离 <=2 km（现做法）")
train_eval(dn & (d<=10), NEG, "B2 下游 且 <=10 km")
train_eval(dn & (d<=5),  NEG, "B3 下游 且 <=5 km")
train_eval(dn & (d<=3),  NEG, "B4 下游 且 <=3 km")
train_eval((d<=2) | (dn & (d<=5)), NEG, "C 并集：距离<=2 或 下游<=5")