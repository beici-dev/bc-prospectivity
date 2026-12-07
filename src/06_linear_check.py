import io, sys, time
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
import pandas as pd, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

import pathlib
ROOT = pathlib.Path(__file__).resolve().parent.parent

X = pd.read_parquet(str(ROOT / "out" / "features.parquet"))
L = pd.read_parquet(str(ROOT / "out" / "labels.parquet"))
cols = X.columns.tolist(); Xa = X.to_numpy(dtype=np.float64)
y = L.y.to_numpy().astype(int); g = L.block.to_numpy()

raw = pd.read_parquet(str(ROOT / "data" / "litho.parquet"))
sd  = pd.read_parquet(str(ROOT / "data" / "samples_dist.parquet"))
s   = raw.merge(sd[["MASTERID","dist_por_km"]], on="MASTERID", how="inner")
Xn = s[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
d = s.dist_por_km.to_numpy(); yn = np.full(len(s), -1); yn[d<=2]=1; yn[d>=10]=0
msk = yn>=0; Xnm, ynm = Xn[msk], yn[msk]
gn = (np.floor(s.LAT.to_numpy()[msk]).astype(int).astype(str) + "_" +
      np.floor(s.LONG.to_numpy()[msk]).astype(int).astype(str))

def run_lin(Xd, yd, gg):
    oof=np.zeros(len(yd))
    for tr,te in GroupKFold(n_splits=5).split(Xd,yd,gg):
        p = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced", C=0.1))
        med = np.nanmedian(Xd[tr],axis=0)
        def fill(A):
            A=A.copy(); i=np.where(np.isnan(A)); A[i]=np.take(med,i[1]); return A
        p.fit(fill(Xd[tr]), yd[tr]); oof[te]=p.predict_proba(fill(Xd[te]))[:,1]
    return roc_auc_score(yd, oof)

t=time.time()
auc_log = run_lin(Xa, y, g)                    # log 变换后的正确处理
auc_raw = run_lin(Xnm, ynm, gn)                # 负值原样、不做 log
print(f"逻辑回归 + 空间CV  ({time.time()-t:.0f}s)")
print(f"  log 变换 + DL/2 处理 : AUC {auc_log:.3f}")
print(f"  原值（负值当浓度）   : AUC {auc_raw:.3f}")
print(f"  差距                 : {auc_raw-auc_log:+.3f}")
pd.DataFrame([{"模型":"逻辑回归","处理":"log+DL/2", "auc":auc_log},
              {"模型":"逻辑回归","处理":"原值",     "auc":auc_raw}]).to_csv(
    str(ROOT / "out" / "linear_check.csv"), index=False, encoding="utf-8-sig")