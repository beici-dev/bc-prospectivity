# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
import io, sys, re, time
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
import pandas as pd, numpy as np

import pathlib
ROOT = pathlib.Path(__file__).resolve().parent.parent
(ROOT / "out").mkdir(exist_ok=True)
(ROOT / "data").mkdir(exist_ok=True)
t0=time.time()
df = pd.read_parquet(str(ROOT / "data" / "litho.parquet"))
sd = pd.read_parquet(str(ROOT / "data" / "samples_dist.parquet"))
s  = df.merge(sd[["MASTERID","dist_por_km"]], on="MASTERID", how="inner")
ana = [c for c in df.columns if re.match(r"^[A-Za-z]{1,3}_(ICP|INA|AAS|FA|NAD|ISE|GRV|LIF)_", c)]
recs=[]
for c in ana:
    v = pd.to_numeric(s[c], errors="coerce"); n = v.notna().sum()
    if n < 12000: continue
    recs.append((c, c.split("_")[0], n, (v<0).sum()/max(n,1)))
prof = pd.DataFrame(recs, columns=["col","elem","n","cens"])
best = prof.sort_values("cens").groupby("elem").head(1)
keep = best[best.cens <= 0.70]["col"].tolist()
print(f"元素列 {len(keep)} 个")

X = pd.DataFrame(index=s.index)
for c in keep:
    v = pd.to_numeric(s[c], errors="coerce").astype(float)
    neg = v < 0
    if neg.any(): v = v.where(~neg, v[neg].abs().median()/2.0)
    X[c] = v

def col(e):
    m=[c for c in X.columns if c.split("_")[0]==e]
    return m[0] if m else None
RATIOS = {"K_Rb":("K","Rb"),"Sr_Y":("Sr","Y"),"Cu_Mo":("Cu","Mo"),"Ba_Sr":("Ba","Sr"),
 "Th_U":("Th","U"),"La_Yb":("La","Yb"),"K_Na":("K","Na"),"Fe_Mg":("Fe","Mg"),"V_Sc":("V","Sc"),
 "Co_Ni":("Co","Ni"),"Pb_Zn":("Pb","Zn"),"Cu_Zn":("Cu","Zn"),"As_Sb":("As","Sb"),"Bi_Sb":("Bi","Sb"),
 "La_Sm":("La","Sm"),"Sm_Yb":("Sm","Yb"),"Rb_Sr":("Rb","Sr"),"Sr_Ca":("Sr","Ca"),"Se_Te":("Se","Te"),
 "Cu_Au":("Cu","Au"),"Cu_Ag":("Cu","Ag"),"Na_Al":("Na","Al"),"Mg_Ca":("Mg","Ca"),"Tl_K":("Tl","K"),
 "Cu_Ni":("Cu","Ni"),"Zn_Cd":("Zn","Cd")}
built=[]
for nm,(a,b) in RATIOS.items():
    ca,cb = col(a), col(b)
    if ca and cb:
        X["R_"+nm] = X[ca] / X[cb].replace(0, np.nan); built.append(nm)
print(f"比值 {len(built)} 个: {', '.join(built)}")
print("缺失:", ", ".join(sorted(set(RATIOS)-set(built))))
Xl = np.log(X.where(X>0))
print("最终特征:", Xl.shape[1])
Xl.to_parquet(str(ROOT / "out" / "features2.parquet"), index=False)
print(f"{time.time()-t0:.0f}s")