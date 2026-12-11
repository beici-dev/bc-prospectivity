# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
import sys, time
import pathlib
ROOT = pathlib.Path(r"<local-path>")
import numpy as np, pandas as pd
from scipy.spatial import cKDTree

t0=time.time()
z = np.load(ROOT/"data"/"hydro_bc.npz")
ids, nds, vlon, vlat, vids = z["ids"], z["nds"], z["vlon"], z["vlat"], z["vids"]
print(f"河段 {len(ids):,}  顶点 {len(vlon):,}", flush=True)

# 顶点 -> 河段 id（用统一坐标做 KDTree，经度按 cos(lat) 缩放）
coords = np.column_stack([vlon*np.cos(np.radians(vlat)), vlat])
tree = cKDTree(coords)
print(f"KDTree 建好 {time.time()-t0:.0f}s", flush=True)

sd = pd.read_parquet(ROOT/"data"/"samples_dist.parquet")
df = pd.read_parquet(ROOT/"data"/"litho.parquet")
s = df.merge(sd[["MASTERID","dist_por_km"]], on="MASTERID", how="inner")
print(f"样点 {len(s):,}", flush=True)

def snap(lon, lat):
    q = np.column_stack([np.asarray(lon)*np.cos(np.radians(lat)), np.asarray(lat)])
    d, i = tree.query(q)
    return ids[vids[i]], d*111.0      # 近似 km

s_reach, s_d = snap(s.LONG.to_numpy(), s.LAT.to_numpy())
s = s.assign(reach=s_reach, snap_km=s_d)
print(f"样点到最近河段距离（km）: 中位 {np.median(s_d):.2f}  90% {np.percentile(s_d,90):.2f}  最大 {s_d.max():.1f}", flush=True)

mf = pd.read_csv(ROOT/"data"/"minfile.csv", encoding="utf-8-sig", skipinitialspace=True, low_memory=False)
mf.columns=[c.strip() for c in mf.columns]
por = mf[mf.DEPOSIT_TYPE_CODE1.astype(str).str.strip().isin(("L01","L02","L03","L04"))]
por = por.dropna(subset=["DECIMAL_LATITUDE","DECIMAL_LONGITUDE"])
d_reach, d_d = snap(por.DECIMAL_LONGITUDE.to_numpy(), por.DECIMAL_LATITUDE.to_numpy())
print(f"矿床 {len(por):,}  到最近河段中位 {np.median(d_d):.2f} km", flush=True)

# 下游传播
nd_map = dict(zip(ids, nds))
def downstream(starts, cap=200000):
    seen=set(); stack=list(starts)
    while stack:
        r=stack.pop()
        if r in seen or r==0: continue
        seen.add(r)
        nxt=nd_map.get(r)
        if nxt: stack.append(nxt)
        if len(seen)>cap: break
    return seen
ds = downstream(d_reach)
print(f"矿床下游河段: {len(ds):,}", flush=True)

s = s.assign(downstream=s.reach.isin(ds))
print(f"\n位于矿床下游的样点: {s.downstream.sum():,} / {len(s):,} = {s.downstream.mean()*100:.1f}%", flush=True)
print(f"  其中距矿床 <=2 km 的: {(s.downstream & (s.dist_por_km<=2)).sum():,}", flush=True)
print(f"  距矿床 <=2 km 但不在下游的: {((~s.downstream) & (s.dist_por_km<=2)).sum():,}", flush=True)

s[["MASTERID","reach","snap_km","downstream","dist_por_km"]].to_parquet(ROOT/"data"/"catchment.parquet", index=False)
print("\n已存 data/catchment.parquet", flush=True)
print(f"总耗时 {time.time()-t0:.0f}s", flush=True)