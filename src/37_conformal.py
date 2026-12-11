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
d  = s.dist_por_km.to_numpy(); dn = s.downstream.fillna(False).to_numpy()
la, lo = s.LAT.to_numpy(), s.LONG.to_numpy()
COLS = [c for c in X.columns if not c.startswith("R_")]
Xa = X[COLS].to_numpy(dtype=np.float32)

POS = dn & (d<=5); NEG = (d>=10)&(~dn)
keep = POS|NEG
y = POS[keep].astype(int)
Xk = Xa[keep]; laK, loK = la[keep], lo[keep]
blk = (np.floor(laK).astype(int).astype(str)+"_"+np.floor(loK).astype(int).astype(str))
print(f"评估集 {len(y):,}  正 {int(y.sum()):,}  块 {len(np.unique(blk))}", flush=True)

def base():
    return HistGradientBoostingClassifier(learning_rate=0.06, max_iter=200, max_leaf_nodes=31,
        min_samples_leaf=40, l2_regularization=1.0, class_weight="balanced", random_state=42)

ALPHA = 0.10
oof_prob = np.zeros(len(y)); in_set = np.zeros(len(y), bool)

for tr, te in GroupKFold(n_splits=5).split(Xk, y, blk):
    fit_i, cal_i = next(iter(GroupKFold(n_splits=4).split(Xk[tr], y[tr], blk[tr])))
    m = base(); m.fit(Xk[tr][fit_i], y[tr][fit_i])
    # 校准集上的 LAC 不合格分数：1 - p(真实类)
    pc = m.predict_proba(Xk[tr][cal_i])
    s_i = 1.0 - pc[np.arange(len(cal_i)), y[tr][cal_i]]
    n = len(s_i)
    q = np.quantile(s_i, min(1.0, np.ceil((n+1)*(1-ALPHA))/n), method="higher")
    # 测试集
    pt = m.predict_proba(Xk[te])
    oof_prob[te] = pt[:,1]
    in_set[te] = pt[:,1] >= (1.0 - q)     # 正类进入集合的判据

print(f"\nAUC {roc_auc_score(y, oof_prob):.3f}", flush=True)
print(f"\n=== LAC 保形预测集，alpha={ALPHA}（目标覆盖 {100*(1-ALPHA):.0f}%）===", flush=True)
recall = in_set[y==1].mean(); fpr = in_set[y==0].mean()
print(f"  正样本被收入（召回）  {recall*100:5.1f}%", flush=True)
print(f"  负样本被误收          {fpr*100:5.1f}%", flush=True)
print(f"  集合覆盖的空间        {in_set.mean()*100:5.1f}%", flush=True)
print(f"  边际覆盖率            {(in_set[y==1].sum()+in_set[y==0].sum())/len(y)*100:5.1f}%  (目标 {100*(1-ALPHA):.0f}%)", flush=True)

q10 = pd.qcut(oof_prob, 10, labels=False, duplicates="drop")
print(f"\n  {'十分位':>6}{'平均分':>9}{'真实正比例':>12}{'入集合':>9}", flush=True)
for i in range(10):
    mm = q10==i
    if mm.sum()==0: continue
    print(f"  {i+1:>6}{oof_prob[mm].mean():>9.3f}{y[mm].mean()*100:>11.1f}%{in_set[mm].mean()*100:>8.1f}%", flush=True)

pd.DataFrame({"y":y,"prob":oof_prob,"in_set":in_set}).to_parquet(ROOT/"out"/"conformal.parquet", index=False)
print("\n已存 out/conformal.parquet", flush=True)