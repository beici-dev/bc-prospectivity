# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
import sys, time
import pathlib
ROOT = pathlib.Path(r"<local-path>")
import numpy as np, shapefile

t0=time.time()
shp = ROOT/"data"/"hydrorivers"/"HydroRIVERS_v10_na_shp"/"HydroRIVERS_v10_na.shp"
sf = shapefile.Reader(str(shp), encoding="utf-8")
fields = [f[0] for f in sf.fields[1:]]
print("字段:", fields, flush=True)
print("要素数:", len(sf), flush=True)

i_id = fields.index("HYRIV_ID"); i_nd = fields.index("NEXT_DOWN")
i_or = fields.index("ORD_STRA") if "ORD_STRA" in fields else None

# BC 大致范围（放宽）
LAT0, LAT1, LON0, LON1 = 45.0, 63.0, -142.0, -110.0
ids, nds, ords, mids, vids = [], [], [], [], []
vlon, vlat = [], []
n_keep = 0
for i, sr in enumerate(sf.iterShapeRecords()):
    pts = sr.shape.points
    if not pts: continue
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    if max(xs) < LON0 or min(xs) > LON1 or max(ys) < LAT0 or min(ys) > LAT1:
        continue
    r = sr.record
    rid = int(r[i_id])
    n_keep += 1
    ids.append(rid); nds.append(int(r[i_nd])); ords.append(int(r[i_or]) if i_or is not None else 0)
    mids.append(pts[len(pts)//2])
    for p in pts:
        vlon.append(p[0]); vlat.append(p[1]); vids.append(n_keep-1)
    if i % 200000 == 0 and i: print(f"  ...{i:,} 要素, 保留 {n_keep:,}, {time.time()-t0:.0f}s", flush=True)
sf.close()
print(f"BC 范围内河段 {n_keep:,}  顶点 {len(vlon):,}  ({time.time()-t0:.0f}s)", flush=True)

np.savez_compressed(ROOT/"data"/"hydro_bc.npz",
    ids=np.array(ids), nds=np.array(nds), ords=np.array(ords),
    mids=np.array(mids), vlon=np.array(vlon), vlat=np.array(vlat), vids=np.array(vids))
print("已存 data/hydro_bc.npz", flush=True)
import collections
print("河流等级分布:", dict(collections.Counter(ords).most_common(8)), flush=True)