# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
import sys
import pathlib
ROOT = pathlib.Path(r"<local-path>")
(ROOT/"out").mkdir(exist_ok=True)
import numpy as np, pandas as pd
from libpysal.weights import DistanceBand
from esda.moran import Moran
from scipy.spatial import cKDTree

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
print(f"评估集 {len(y):,}", flush=True)

# 投影坐标（km）
coords = np.column_stack([loK*np.cos(np.radians(laK)), laK]) * 111.0
tree = cKDTree(coords)

print("\n=== 目标变量的空间相关图（Moran's I vs 距离带）===", flush=True)
print(f"{'距离带(km)':>12}{'Moran I':>11}{'p':>8}{'邻居数':>9}", flush=True)
rows=[]
for dist in (10, 25, 50, 100, 150, 200, 300, 400):
    try:
        w = DistanceBand(coords, threshold=dist, binary=True, silence_warnings=True)
        if w.mean_neighbors < 3: continue
        mi = Moran(y, w, permutations=199)
        print(f"{dist:>12}{mi.I:>+11.3f}{mi.p_sim:>8.3f}{w.mean_neighbors:>9.0f}", flush=True)
        rows.append({"dist_km":dist,"moran":mi.I,"p":mi.p_sim,"nbrs":w.mean_neighbors})
    except Exception as e:
        print(f"{dist:>12}  失败 {str(e)[:40]}", flush=True)
pd.DataFrame(rows).to_csv(ROOT/"out"/"correlogram.csv", index=False, encoding="utf-8-sig")

if rows:
    half = next((r for r in rows if r["moran"] < 0.5*rows[0]["moran"]), None)
    print(f"\n自相关半衰距离 ≈ {half['dist_km'] if half else '>400'} km", flush=True)
    print(f"→ 块大小应大于此值，即 {half['dist_km']*2 if half else 800} km 左右", flush=True)
    print(f"（1° ≈ 111 km，3° ≈ 333 km）", flush=True)