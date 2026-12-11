# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
import io, sys, time
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
import pandas as pd, numpy as np

import pathlib
ROOT = pathlib.Path(__file__).resolve().parent.parent
(ROOT / "out").mkdir(exist_ok=True)
(ROOT / "data").mkdir(exist_ok=True)
DATA = ROOT / "data"
OUT  = ROOT / "out"
OUT.mkdir(exist_ok=True)

df  = pd.read_parquet(str(ROOT / "data" / "litho.parquet"))
mf  = pd.read_csv(str(ROOT / "data" / "minfile.csv"), encoding="utf-8-sig", skipinitialspace=True, low_memory=False)
mf.columns = [c.strip() for c in mf.columns]
for c in ("DEPOSIT_TYPE_CODE1","STATUS_DESCRIPTION"):
    mf[c] = mf[c].astype(str).str.strip()

# 斑岩铜家族
POR = {"L01","L02","L03","L04"}
por = mf[mf.DEPOSIT_TYPE_CODE1.isin(POR)].dropna(subset=["DECIMAL_LATITUDE","DECIMAL_LONGITUDE"])
print("斑岩类矿床数:", len(por))
print(por.STATUS_DESCRIPTION.value_counts().to_string())

# 只取水系/湖泊沉积物
s = df[df.TYPE2.isin(["STRM","LAKE"])].dropna(subset=["LAT","LONG"]).reset_index(drop=True)
print(f"\n化探样点（水系+湖泊）: {len(s)}")

def hav(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = p2 - p1
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp/2)**2 + np.cos(p1)*np.cos(p2)*np.sin(dl/2)**2
    return 2*R*np.arcsin(np.sqrt(a))

t0=time.time()
slat = s.LAT.to_numpy(); slon = s.LONG.to_numpy()
plat = por.DECIMAL_LATITUDE.to_numpy(); plon = por.DECIMAL_LONGITUDE.to_numpy()
mind = np.full(len(s), np.inf)
for i in range(len(plat)):
    d = hav(slat, slon, plat[i], plon[i])
    np.minimum(mind, d, out=mind)
s["dist_por_km"] = mind
print(f"最近距离计算完成 {time.time()-t0:.0f}s")

for r in (1,2,3,5,10):
    print(f"  距斑岩矿床 ≤{r:>2} km: {(mind<=r).sum():6d} 个样点")
print("\n距离分位数:", np.round(np.percentile(mind,[1,5,25,50,75,95]),1))
s[["MASTERID","LAT","LONG","TYPE2","dist_por_km"]].to_parquet(str(ROOT / "data" / "samples_dist.parquet"), index=False)
print("\n已存", DATA / "samples_dist.parquet")