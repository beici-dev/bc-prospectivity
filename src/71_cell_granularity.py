# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
import pathlib
ROOT = pathlib.Path(r"<local-path>")
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, GroupKFold, train_test_split
from sklearn.metrics import roc_auc_score

def grf(n, size, rng, rng_km):
    g=rng.normal(size=(n,n)); yy,xx=np.mgrid[0:n,0:n]; c=n//2
    d2=(xx-c)**2+(yy-c)**2; L=rng_km/size*n
    K=np.exp(-d2/(2*L*L)); K/=K.sum()
    z=np.fft.irfft2(np.fft.rfft2(g)*np.fft.rfft2(K), s=(n,n))
    return (z-z.mean())/z.std()

def make():
    return HistGradientBoostingClassifier(learning_rate=0.1,max_iter=120,max_leaf_nodes=31,
        min_samples_leaf=30,l2_regularization=1.0,class_weight="balanced",random_state=42)

def locatability(X, cells, max_cells=25):
    s=pd.Series(cells); top=s.value_counts().head(max_cells).index
    m=np.isin(cells,top); Xm,cm=X[m],cells[m]
    if len(top)<2: return np.nan
    Xtr,Xte,ctr,cte=train_test_split(Xm,cm,test_size=0.3,random_state=0,stratify=cm)
    return (make().fit(Xtr,ctr).predict(Xte)==cte).mean()*len(top)

SIZE=200.0; N=20000; BLOCK=20.0
rng=np.random.default_rng(0); G=300
field=grf(G,SIZE,rng,40.0)
x=rng.uniform(0,SIZE,N); y=rng.uniform(0,SIZE,N)
ix=np.clip((x/SIZE*G).astype(int),0,G-1); iy=np.clip((y/SIZE*G).astype(int),0,G-1)
z=field[iy,ix]+rng.normal(0,0.35,N); lab=(z>np.quantile(z,0.75)).astype(int)
smooth=[np.sin(x/(13+i*7))+np.cos(y/(11+i*5)) for i in range(5)]
F=np.c_[[s+rng.normal(0,0.3,N) for s in smooth]].T
blk=(np.floor(x/BLOCK).astype(int).astype(str)+"_"+np.floor(y/BLOCK).astype(int).astype(str))
rf=list(StratifiedKFold(5,shuffle=True,random_state=0).split(F,lab))
sf=list(GroupKFold(n_splits=5).split(F,lab,blk))

def cvauc(X,folds):
    oof=np.zeros(len(lab))
    for tr,te in folds:
        m=make().fit(X[tr],lab[tr]); oof[te]=m.predict_proba(X[te])[:,1]
    return roc_auc_score(lab,oof)

print(f"块固定 {BLOCK:.0f} km；只改「位置编号」的粗细（该编号对标签无直接信息）", flush=True)
print(f"{'编号边长':>10}{'定位倍数':>10}{'随机CV':>9}{'空间CV':>9}{'虚高':>9}", flush=True)
rows=[]
for ck in (None, 10.0, 5.0, 2.0, 1.0):
    if ck is None:
        X=F; cell=(np.floor(x/40).astype(int).astype(str)+"_"+np.floor(y/40).astype(int).astype(str))
    else:
        cid=(np.floor(x/ck).astype(int)*10000+np.floor(y/ck).astype(int)).astype(np.float32)
        X=np.c_[F, cid]
        cell=(np.floor(x/40).astype(int).astype(str)+"_"+np.floor(y/40).astype(int).astype(str))
    loc=locatability(X, cell)
    r=cvauc(X,rf); s=cvauc(X,sf)
    tag="无" if ck is None else f"{ck:.0f} km"
    print(f"{tag:>10}{loc:>10.1f}{r:>9.4f}{s:>9.4f}{r-s:>+9.4f}", flush=True)
    rows.append({"cell_km":ck,"locatability":loc,"random":r,"spatial":s,"inflation":r-s})
pd.DataFrame(rows).to_csv(ROOT/"out"/"locatability_sweep2.csv", index=False, encoding="utf-8-sig")
print("\n已存 out/locatability_sweep2.csv", flush=True)