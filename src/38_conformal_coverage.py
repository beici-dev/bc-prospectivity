# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
import sys
import pathlib
ROOT = pathlib.Path(r"<local-path>")
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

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
y = POS[keep].astype(int); Xk = Xa[keep]
laK, loK = la[keep], lo[keep]
blk = (np.floor(laK).astype(int).astype(str)+"_"+np.floor(loK).astype(int).astype(str))

def base():
    return HistGradientBoostingClassifier(learning_rate=0.06, max_iter=200, max_leaf_nodes=31,
        min_samples_leaf=40, l2_regularization=1.0, class_weight="balanced", random_state=42)

ALPHA=0.10
covered = np.zeros(len(y), bool); set_has_pos = np.zeros(len(y), bool); set_size = np.zeros(len(y))
for tr, te in GroupKFold(n_splits=5).split(Xk, y, blk):
    fit_i, cal_i = next(iter(GroupKFold(n_splits=4).split(Xk[tr], y[tr], blk[tr])))
    m = base(); m.fit(Xk[tr][fit_i], y[tr][fit_i])
    pc = m.predict_proba(Xk[tr][cal_i])
    s_i = 1.0 - pc[np.arange(len(cal_i)), y[tr][cal_i]]
    n = len(s_i)
    q = np.quantile(s_i, min(1.0, np.ceil((n+1)*(1-ALPHA))/n), method="higher")
    pt = m.predict_proba(Xk[te])
    has_pos = pt[:,1] >= (1.0 - q)
    has_neg = pt[:,0] >= (1.0 - q)
    set_has_pos[te] = has_pos
    set_size[te] = has_pos.astype(int) + has_neg.astype(int)
    covered[te] = np.where(y[te]==1, has_pos, has_neg)

print("=== 保形预测集的真实覆盖率（alpha=0.10，目标 90%）===", flush=True)
print(f"  总体覆盖            {covered.mean()*100:5.1f}%", flush=True)
print(f"  正样本覆盖          {covered[y==1].mean()*100:5.1f}%", flush=True)
print(f"  负样本覆盖          {covered[y==0].mean()*100:5.1f}%", flush=True)
print(f"  集合平均大小        {set_size.mean():.2f} 类 / 2", flush=True)
print(f"  正类进入集合的比例  {set_has_pos.mean()*100:5.1f}%  （= 圈定的面积）", flush=True)
print(f"\n  正类集合的精确率    {y[set_has_pos].mean()*100:5.1f}%", flush=True)
print(f"  正类集合的召回      {set_has_pos[y==1].mean()*100:5.1f}%", flush=True)

print("\n=== 交换性假设检验 ===", flush=True)
print("  保形预测要求校准集与测试集可交换。", flush=True)
print("  本项目用空间分块划分，两组来自不同区块——交换性被破坏。", flush=True)
print(f"  理论覆盖应为 90%，实测总体 {covered.mean()*100:.1f}%，"
      f"{'基本符合' if abs(covered.mean()-0.9)<0.05 else '有明显偏离'}", flush=True)