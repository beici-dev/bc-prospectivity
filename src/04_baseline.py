import io, sys, time
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
import pandas as pd, numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.metrics import roc_auc_score

import pathlib
ROOT = pathlib.Path(__file__).resolve().parent.parent

X = pd.read_parquet(str(ROOT / "out" / "features.parquet"))
L = pd.read_parquet(str(ROOT / "out" / "labels.parquet"))
Xa = np.ascontiguousarray(X.to_numpy(dtype=np.float32))
y  = L.y.to_numpy().astype(int); g = L.block.to_numpy()
print("X:", Xa.shape, " 正样本:", int(y.sum()), f"({y.mean()*100:.2f}%)", " 空间块:", len(np.unique(g)))

def make():
    return HistGradientBoostingClassifier(
        learning_rate=0.06, max_iter=250, max_leaf_nodes=31,
        min_samples_leaf=40, l2_regularization=1.0,
        class_weight="balanced", random_state=42)

def run_cv(Xd, yd, groups, spatial):
    oof = np.zeros(len(yd)); rs = []
    it = GroupKFold(n_splits=5).split(Xd, yd, groups) if spatial else \
         StratifiedKFold(n_splits=5, shuffle=True, random_state=0).split(Xd, yd)
    for tr, te in it:
        m = make(); m.fit(Xd[tr], yd[tr]); rs.append(m)
        oof[te] = m.predict_proba(Xd[te])[:,1]
    auc = roc_auc_score(yd, oof)
    order = np.argsort(-oof); out = {"auc": auc}
    for p in (0.05,0.10,0.20):
        k=int(len(yd)*p); cap=yd[order[:k]].sum()/yd.sum()
        out[f"cap{int(p*100)}"]=cap; out[f"lift{int(p*100)}"]=cap/p
    return out, oof, rs

t0=time.time()
res_sp, oof_sp, _ = run_cv(Xa, y, g, spatial=True)
print(f"\n【正确做法】未检出 DL/2 + 空间分块 CV   ({time.time()-t0:.0f}s)")
print(f"  AUC  {res_sp['auc']:.3f}")
for p in (5,10,20):
    print(f"  圈定 {p:>2}% → 捕获 {res_sp[f'cap{p}']*100:5.1f}%   提升 {res_sp[f'lift{p}']:.1f}×")

# 错误做法
raw = pd.read_parquet(str(ROOT / "data" / "litho.parquet"))
sd  = pd.read_parquet(str(ROOT / "data" / "samples_dist.parquet"))
s   = raw.merge(sd[["MASTERID","dist_por_km"]], on="MASTERID", how="inner")
cols = X.columns.tolist()
Xn = s[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
d = s.dist_por_km.to_numpy(); yn = np.full(len(s), -1); yn[d<=2]=1; yn[d>=10]=0
msk = yn>=0; Xnm, ynm = Xn[msk], yn[msk]
t1=time.time()
res_nv, _, _ = run_cv(Xnm, ynm, None, spatial=False)
print(f"\n【错误做法】负值当浓度 + 随机划分 CV   ({time.time()-t1:.0f}s)")
print(f"  AUC  {res_nv['auc']:.3f}")
for p in (5,10,20):
    print(f"  圈定 {p:>2}% → 捕获 {res_nv[f'cap{p}']*100:5.1f}%   提升 {res_nv[f'lift{p}']:.1f}×")

pd.DataFrame([{"方式":"正确 DL/2+空间CV", **res_sp},{"方式":"错误 原值+随机CV", **res_nv}]).to_csv(
    str(ROOT / "out" / "baseline_result.csv"), index=False, encoding="utf-8-sig")
np.save(str(ROOT / "out" / "oof_correct.npy"), oof_sp)
print("\n已存结果")