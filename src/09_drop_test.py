# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
import sys
import pandas as pd, numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

import pathlib
ROOT = pathlib.Path(__file__).resolve().parent.parent
(ROOT / "out").mkdir(exist_ok=True)
(ROOT / "data").mkdir(exist_ok=True)

X  = pd.read_parquet(str(ROOT / "out" / "features2.parquet"))
L  = pd.read_parquet(str(ROOT / "out" / "labels.parquet"))
sd = pd.read_parquet(str(ROOT / "data" / "samples_dist.parquet"))
df = pd.read_parquet(str(ROOT / "data" / "litho.parquet"))
s  = df.merge(sd[["MASTERID","dist_por_km"]], on="MASTERID", how="inner")
msk = (s.dist_por_km.to_numpy()<=2)|(s.dist_por_km.to_numpy()>=10)
cols = [c for c in X.columns if not c.startswith("R_")]
Xall = X[cols].to_numpy(dtype=np.float32)[msk]
y = L.y.to_numpy().astype(int); g = L.block.to_numpy()

def make(): return HistGradientBoostingClassifier(learning_rate=0.06, max_iter=200, max_leaf_nodes=31,
    min_samples_leaf=40, l2_regularization=1.0, class_weight="balanced", random_state=42)

folds=list(GroupKFold(n_splits=5).split(Xall,y,g))
print("=== 逐折 AUC ===", flush=True)
aucs=[]
for i,(tr,te) in enumerate(folds):
    m=make(); m.fit(Xall[tr],y[tr]); a=roc_auc_score(y[te],m.predict_proba(Xall[te])[:,1]); aucs.append(a)
    print(f"  fold {i}: {a:.3f}  (训练正样本 {y[tr].sum()})", flush=True)
print(f"  均值 {np.mean(aucs):.3f} ± {np.std(aucs):.3f}", flush=True)

def cv_eval(keep, tag):
    idx=[cols.index(c) for c in keep]
    oof=np.zeros(len(y))
    for tr,te in folds:
        m=make(); m.fit(Xall[tr][:,idx],y[tr]); oof[te]=m.predict_proba(Xall[te][:,idx])[:,1]
    auc=roc_auc_score(y,oof); o=np.argsort(-oof); k=int(len(y)*0.10)
    print(f"  {tag:<34} {len(keep):3d} 特征  AUC {auc:.3f}  10%捕获 {y[o[:k]].sum()/y.sum()*100:5.1f}%", flush=True)
    return auc

print("\n=== 剔除实验 ===", flush=True)
CU_SET=["Cu_ICP_PPM","Mo_ICP_PPM","Au_ICP_PPB","As_ICP_PPM","Sb_ICP_PPM","Ba_ICP_PPM",
        "Sr_ICP_PPM","K_ICP_PCT","Rb_INA_PPM","Th_INA_PPM","U_NAD_PPM"]
res={}
res["全特征"]=cv_eval(cols,"全特征 60")
res["去Ni"]=cv_eval([c for c in cols if c!="Ni_ICP_PPM"],"去 Ni")
res["去镁铁组"]=cv_eval([c for c in cols if c not in ("Ni_ICP_PPM","V_ICP_PPM","Ti_ICP_PCT","Mg_ICP_PCT","Cr_ICP_PPM","Co_ICP_PPM")],"去 Ni+V+Ti+Mg+Cr+Co")
res["只留Cu系"]=cv_eval([c for c in CU_SET if c in cols],"只留 Cu-Mo-Au-As-Sb-Ba-Sr-K-Rb-Th-U")
pd.Series(res).to_csv(str(ROOT / "out" / "drop_test.csv"), encoding="utf-8-sig")
print("\n结论: 去掉镁铁组后 AUC 变化 = {0:+.3f}".format(res["去镁铁组"]-res["全特征"]), flush=True)
print("      只用 11 个 Cu 系元素 AUC 变化 = {0:+.3f}".format(res["只留Cu系"]-res["全特征"]), flush=True)