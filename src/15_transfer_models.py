# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
import sys
import pathlib
ROOT = pathlib.Path(r"<local-path>")
import pandas as pd, numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

X  = pd.read_parquet(ROOT/"out"/"features2.parquet")
sd = pd.read_parquet(ROOT/"data"/"samples_dist.parquet")
df = pd.read_parquet(ROOT/"data"/"litho.parquet")
s  = df.merge(sd[["MASTERID","dist_por_km"]], on="MASTERID", how="inner")
cols = [c for c in X.columns if not c.startswith("R_")]
Xall = X[cols].to_numpy(dtype=np.float32)
d = s.dist_por_km.to_numpy(); la, lo = s.LAT.to_numpy(), s.LONG.to_numpy()
y = np.full(len(s), -1); y[d<=2]=1; y[d>=10]=0
msk = y>=0

def hgb(): return HistGradientBoostingClassifier(learning_rate=0.06, max_iter=200, max_leaf_nodes=31,
    min_samples_leaf=40, l2_regularization=1.0, class_weight="balanced", random_state=42)

def ev(m, tr, te):
    m.fit(Xall[tr], y[tr]); oof = m.predict_proba(Xall[te])[:,1]
    a = roc_auc_score(y[te], oof); o = np.argsort(-oof); k=int(len(te)*0.10)
    cap = y[te][o[:k]].sum()/y[te].sum()
    return a, cap

print("=== 区域迁移：南北互测 ===", flush=True)
for tag, cond_tr, cond_te in [
  ("南(纬度<55) 训练 → 北 测试", (msk)&(la<55), (msk)&(la>=55)),
  ("北(纬度>=55) 训练 → 南 测试", (msk)&(la>=55), (msk)&(la<55)),
]:
    tr = np.where(cond_tr)[0]; te = np.where(cond_te)[0]
    if y[tr].sum()<50 or y[te].sum()<50:
        print(f"  {tag}: 正样本不足", flush=True); continue
    a, cap = ev(hgb(), tr, te)
    print(f"  {tag}   正训 {int(y[tr].sum()):4d} 正测 {int(y[te].sum()):4d}  AUC {a:.3f}  10%捕获 {cap*100:5.1f}%", flush=True)

print("\n=== 模型对比（空间分块 CV，5 折）===", flush=True)
folds = list(GroupKFold(n_splits=5).split(Xall[msk], y[msk],
             (np.floor(la[msk]).astype(int).astype(str)+"_"+np.floor(lo[msk]).astype(int).astype(str))))
models = {
 "HistGradientBoosting": hgb,
 "逻辑回归": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced", C=0.1)),
 "随机森林": lambda: RandomForestClassifier(n_estimators=200, min_samples_leaf=20, class_weight="balanced_subsample", n_jobs=8, random_state=42),
}
for name, mk in models.items():
    oof = np.zeros(int(msk.sum()))
    Xm = Xall[msk]; ym = y[msk]
    for tr, te in folds:
        m = mk()
        if name == "逻辑回归":
            med = np.nanmedian(Xm[tr], axis=0)
            def fill(A, med=med):
                A = A.copy(); i = np.where(np.isnan(A)); A[i] = np.take(med, i[1]); return A
            m.fit(fill(Xm[tr]), ym[tr]); oof[te] = m.predict_proba(fill(Xm[te]))[:,1]
        else:
            m.fit(Xm[tr], ym[tr]); oof[te] = m.predict_proba(Xm[te])[:,1]
    a = roc_auc_score(ym, oof); o=np.argsort(-oof); k=int(len(ym)*0.10)
    print(f"  {name:<22} AUC {a:.3f}  10%捕获 {ym[o[:k]].sum()/ym.sum()*100:5.1f}%", flush=True)