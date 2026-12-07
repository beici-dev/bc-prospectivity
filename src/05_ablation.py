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
cols = X.columns.tolist()
Xa = np.ascontiguousarray(X.to_numpy(dtype=np.float32))
y  = L.y.to_numpy().astype(int); g = L.block.to_numpy()

raw = pd.read_parquet(str(ROOT / "data" / "litho.parquet"))
sd  = pd.read_parquet(str(ROOT / "data" / "samples_dist.parquet"))
s   = raw.merge(sd[["MASTERID","dist_por_km"]], on="MASTERID", how="inner")
Xn = s[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
d = s.dist_por_km.to_numpy(); yn = np.full(len(s), -1); yn[d<=2]=1; yn[d>=10]=0
msk = yn>=0
Xnm, ynm = Xn[msk], yn[msk]
gn = (np.floor(s.LAT.to_numpy()[msk]).astype(int).astype(str) + "_" +
      np.floor(s.LONG.to_numpy()[msk]).astype(int).astype(str))
print("正样本:", int(ynm.sum()), " 空间块:", len(np.unique(gn)), " 与正确组一致:", len(y)==len(ynm))

def make():
    return HistGradientBoostingClassifier(learning_rate=0.06, max_iter=250, max_leaf_nodes=31,
        min_samples_leaf=40, l2_regularization=1.0, class_weight="balanced", random_state=42)

def run(Xd, yd, groups, spatial):
    oof=np.zeros(len(yd))
    it = GroupKFold(n_splits=5).split(Xd,yd,groups) if spatial else \
         StratifiedKFold(n_splits=5,shuffle=True,random_state=0).split(Xd,yd)
    for tr,te in it:
        m=make(); m.fit(Xd[tr],yd[tr]); oof[te]=m.predict_proba(Xd[te])[:,1]
    auc=roc_auc_score(yd,oof); o=np.argsort(-oof); r={"auc":auc}
    for p in (0.05,0.10,0.20):
        k=int(len(yd)*p); c=yd[o[:k]].sum()/yd.sum(); r[f"cap{int(p*100)}"]=c; r[f"lift{int(p*100)}"]=c/p
    return r

rows=[]
for name, Xd, yd, gg, sp in [
 ("A 正确 + 空间CV", Xa, y, g, True),
 ("B 正确 + 随机CV", Xa, y, None, False),
 ("C 原值 + 空间CV", Xnm, ynm, gn, True),
 ("D 原值 + 随机CV", Xnm, ynm, None, False)]:
    t=time.time(); r=run(Xd, yd, gg, sp)
    print(f"{name:<18} AUC {r['auc']:.3f}   10%捕获 {r['cap10']*100:5.1f}%   提升 {r['lift10']:.2f}×   ({time.time()-t:.0f}s)")
    rows.append({"配置":name, **r})
pd.DataFrame(rows).to_csv(str(ROOT / "out" / "ablation.csv"), index=False, encoding="utf-8-sig")
A,B,C,D = rows
print("\n=== 谁造成了虚高 ===")
print(f"  未检出不处理（A→C）: {C['auc']-A['auc']:+.3f} AUC")
print(f"  随机划分    （A→B）: {B['auc']-A['auc']:+.3f} AUC")
print(f"  两者叠加    （A→D）: {D['auc']-A['auc']:+.3f} AUC")