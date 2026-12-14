# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
import sys, time
import pathlib
ROOT = pathlib.Path(__file__).resolve().parent.parent
(ROOT / "out").mkdir(exist_ok=True)
import pandas as pd, numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

X  = pd.read_parquet(ROOT/"out"/"features2.parquet")
sd = pd.read_parquet(ROOT/"data"/"samples_dist.parquet")
df = pd.read_parquet(ROOT/"data"/"litho.parquet")
s  = df.merge(sd[["MASTERID","dist_por_km"]], on="MASTERID", how="inner")
mf = pd.read_csv(ROOT/"data"/"minfile.csv", encoding="utf-8-sig", skipinitialspace=True, low_memory=False)
mf.columns = [c.strip() for c in mf.columns]
for c in ("DEPOSIT_TYPE_CODE1","STATUS_DESCRIPTION"): mf[c] = mf[c].astype(str).str.strip()

la, lo = s.LAT.to_numpy(), s.LONG.to_numpy()
d_all = s.dist_por_km.to_numpy()

def hav(a1,o1,a2,o2):
    R=6371.0; p1,p2=np.radians(a1),np.radians(a2)
    x=np.sin((p2-p1)/2)**2+np.cos(p1)*np.cos(p2)*np.sin(np.radians(o2-o1)/2)**2
    return 2*R*np.arcsin(np.sqrt(x))

# 严格矿床（真实矿山/勘探过的）
strict = mf[mf.DEPOSIT_TYPE_CODE1.isin(("L01","L02","L03","L04")) &
            mf.STATUS_DESCRIPTION.isin(("Producer","Past Producer","Developed Prospect"))]
strict = strict.dropna(subset=["DECIMAL_LATITUDE","DECIMAL_LONGITUDE"])
md = np.full(len(s), np.inf)
for a,b in zip(strict.DECIMAL_LATITUDE.to_numpy(), strict.DECIMAL_LONGITUDE.to_numpy()):
    np.minimum(md, hav(la,lo,a,b), out=md)
print(f"严格矿床 {len(strict)} 处", flush=True)

# 训练集：离任何严格矿床 >= 25 km（确保没见过它们）
train_ok = md >= 25
# 训练标签：用宽松矿床（离任何斑岩类 > 2km 为负，<10km 丢弃）
y = np.where(d_all <= 2, 1, 0)
tr = train_ok & ((d_all <= 2) | (d_all >= 10))
print(f"训练集 {tr.sum()}  (正 {int(y[tr].sum())})", flush=True)

# 测试集：严格矿床 2 km 内的样点
test = md <= 2
print(f"测试样点 {test.sum()}（这些样点的 25 km 内没有任何严格矿床进入训练）", flush=True)

COLS = [c for c in X.columns if not c.startswith("R_")]
Xa = X[COLS].to_numpy(dtype=np.float32)

m = HistGradientBoostingClassifier(learning_rate=0.06, max_iter=250, max_leaf_nodes=31,
    min_samples_leaf=40, l2_regularization=1.0, class_weight="balanced", random_state=42)
t0=time.time()
m.fit(Xa[tr], y[tr])
print(f"训练完成 {time.time()-t0:.0f}s", flush=True)

# 对全省所有样点打分
score = m.predict_proba(Xa)[:,1]
# 背景：离任何斑岩类矿床 >= 10 km 的样点
bg = (d_all >= 10)
auc = roc_auc_score(np.r_[np.ones(test.sum()), np.zeros(bg.sum())], np.r_[score[test], score[bg]])
print(f"\n留出检验 AUC（真实矿床 vs 背景）= {auc:.3f}", flush=True)

# 这些真实矿床落在全省打分的哪个百分位
pct = (score[:,None] > score[test][None,:]).mean(axis=0)
print(f"\n真实矿床样点的百分位：", flush=True)
for q in (50, 75, 90, 95):
    print(f"  {q}% 分位 = {np.percentile(pct,q)*100:.1f}%", flush=True)
print(f"  中位数 = {np.median(pct)*100:.1f}%", flush=True)

# 圈定面积 vs 捕获
o = np.argsort(-score); order_rank = np.empty(len(score), int); order_rank[o] = np.arange(len(score))
for frac in (0.05, 0.10, 0.20):
    k = int(len(score)*frac)
    caught = (order_rank[test] < k).sum()
    print(f"  圈定全省 {frac*100:.0f}% 面积 → 覆盖 {caught}/{test.sum()} = {caught/test.sum()*100:.1f}% 的真实矿床样点", flush=True)
# the numbers the manuscript quotes, saved so the audit can trace them
summary = {"median_percentile": round(float(np.median(pct)) * 100, 1),
           "p75": round(float(np.percentile(pct, 75)) * 100, 1),
           "p90": round(float(np.percentile(pct, 90)) * 100, 1),
           "auc": round(float(auc), 4), "n_test": int(test.sum()),
           "n_test_pos": int(y[test].sum()),
           "n_train": int(tr.sum()), "n_train_pos": int(y[tr].sum()),
           "train_pos_rate_pct": round(float(y[tr].mean()) * 100, 2),
           "test_lat_min": round(float(s.LAT.to_numpy()[test].min()), 1),
           "test_lat_max": round(float(s.LAT.to_numpy()[test].max()), 1),
           "test_lon_min": round(float(s.LONG.to_numpy()[test].min()), 1),
           "test_lon_max": round(float(s.LONG.to_numpy()[test].max()), 1)}
pd.DataFrame([summary]).to_csv(ROOT/"out"/"holdout_summary.csv", index=False)
np.save(ROOT/"out"/"holdout_score.npy", score)
pd.DataFrame({"md_km": md, "score": score}).to_parquet(ROOT/"out"/"holdout.parquet", index=False)
print("\n已存 holdout.parquet", flush=True)