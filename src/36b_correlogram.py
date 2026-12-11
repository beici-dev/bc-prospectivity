# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
import sys
import pathlib
ROOT = pathlib.Path(r"<local-path>")
(ROOT/"out").mkdir(exist_ok=True)
import numpy as np, pandas as pd
from libpysal.weights import DistanceBand
from esda.moran import Moran

X  = pd.read_parquet(ROOT/"out"/"features2.parquet")
ct = pd.read_parquet(ROOT/"data"/"catchment.parquet")
df = pd.read_parquet(ROOT/"data"/"litho.parquet")
sd = pd.read_parquet(ROOT/"data"/"samples_dist.parquet")
s  = df.merge(sd[["MASTERID","dist_por_km"]], on="MASTERID", how="inner").merge(
        ct[["MASTERID","downstream"]], on="MASTERID", how="left")
d  = s.dist_por_km.to_numpy(); dn = s.downstream.fillna(False).to_numpy()
la, lo = s.LAT.to_numpy(), s.LONG.to_numpy()
keep = (d<=2) | ((d>=10)&(~dn))
y = (d<=2)[keep].astype(int)
laK, loK = la[keep], lo[keep]
coords = np.column_stack([loK*np.cos(np.radians(laK)), laK]) * 111.0

# 已知小距离段结果；大距离段用 8000 点抽样，避免 O(n^2) 内存爆炸
rows = [{"dist_km":10,"moran":0.666,"p":0.005,"nbrs":29},
        {"dist_km":25,"moran":0.347,"p":0.005,"nbrs":156},
        {"dist_km":50,"moran":0.140,"p":0.005,"nbrs":542}]
rng = np.random.default_rng(0)
sub = rng.choice(len(y), size=min(8000, len(y)), replace=False)
cs, ys = coords[sub], y[sub]
print("=== 大距离段（8,000 点抽样）===", flush=True)
print(f"{'距离(km)':>10}{'Moran I':>11}{'p':>8}{'邻居':>7}", flush=True)
for dist in (75, 100, 150, 200, 300):
    try:
        w = DistanceBand(cs, threshold=dist, binary=True, silence_warnings=True)
        mi = Moran(ys, w, permutations=199)
        print(f"{dist:>10}{mi.I:>+11.3f}{mi.p_sim:>8.3f}{w.mean_neighbors:>7.0f}", flush=True)
        rows.append({"dist_km":dist,"moran":float(mi.I),"p":float(mi.p_sim),"nbrs":float(w.mean_neighbors)})
    except Exception as e:
        print(f"{dist:>10}  失败: {str(e)[:40]}", flush=True)

dfout = pd.DataFrame(rows).sort_values("dist_km")
dfout.to_csv(ROOT/"out"/"correlogram.csv", index=False, encoding="utf-8-sig")
print("\n=== 空间相关图 ===", flush=True)
for _,r in dfout.iterrows():
    bar = "#"*max(0,int(r.moran*40))
    print(f"  {r.dist_km:>4.0f} km  {r.moran:+.3f}  {bar}", flush=True)

# 线性插值找 I = 0 的距离
x = dfout.dist_km.to_numpy(); z = dfout.moran.to_numpy()
zero = None
for i in range(len(x)-1):
    if z[i] > 0 >= z[i+1]:
        zero = x[i] + (x[i+1]-x[i]) * z[i]/(z[i]-z[i+1]); break
print(f"\n自相关过零距离 ≈ {zero:.0f} km" if zero else "\n自相关未过零", flush=True)
if zero:
    print(f"→ 空间块应 > {zero:.0f} km；1° = 111 km，3° = 333 km", flush=True)