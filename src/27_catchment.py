# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
"""Catchment-aware labels from a river network.

A stream-sediment sample integrates everything upstream of it, not a circle around it.
This script replaces the distance threshold with a downstream test:

    sample is positive if the reach it sits on drains a deposit

Status: implemented and self-tested, NOT YET RUN on real data. The HydroRIVERS North
America archive (63 MB) would not download reliably from this host. Run:

    python src/27_catchment.py --selftest      # verifies the traversal logic
    python src/27_catchment.py --run           # needs data/hydrorivers/ present

Data: https://data.hydrosheds.org/file/HydroRIVERS/HydroRIVERS_v10_na_shp.zip
Fields used: HYRIV_ID (reach id), NEXT_DOWN (downstream reach id, 0 at the outlet).
"""
import sys, argparse
import pathlib
ROOT = pathlib.Path(__file__).resolve().parent.parent
import numpy as np
import pandas as pd


def build_downstream(next_down: dict, starts, max_steps: int = 10000):
    """All reaches reachable by following NEXT_DOWN from `starts`, inclusive."""
    seen = set()
    stack = list(starts)
    steps = 0
    while stack:
        r = stack.pop()
        if r in seen or r == 0 or r is None:
            continue
        seen.add(r)
        steps += 1
        if steps > max_steps:
            raise RuntimeError("traversal did not terminate: cycle in NEXT_DOWN?")
        nxt = next_down.get(r)
        if nxt is not None:
            stack.append(nxt)
    return seen


def selftest():
    """A Y-shaped network: two headwaters join, then flow to an outlet.

        1 --\
             3 --> 4 --> 0
        2 --/

    A deposit on reach 1 must mark 1, 3 and 4 as downstream. Reach 2 must NOT be marked,
    because it is upstream of the confluence.
    """
    nd = {1: 3, 2: 3, 3: 4, 4: 0, 0: 0}
    got = build_downstream(nd, [1])
    want = {1, 3, 4}
    assert got == want, f"expected {want}, got {got}"

    got2 = build_downstream(nd, [2])
    assert got2 == {2, 3, 4}, got2
    assert 1 not in got2, "an upstream reach must not be marked"

    # both headwaters marked -> same set
    assert build_downstream(nd, [1, 2]) == {1, 2, 3, 4}

    # no deposit -> nothing marked
    assert build_downstream(nd, []) == set()

    # a cycle must terminate (the visited set handles it) and cover exactly the loop
    assert build_downstream({1: 2, 2: 1}, [1]) == {1, 2}

    # a self-loop must not spin
    assert build_downstream({5: 5}, [5]) == {5}

    print("selftest passed: downstream traversal, confluence, cycle guard")


def read_reaches(shp_path):
    import shapefile
    sf = shapefile.Reader(str(shp_path), encoding="utf-8")
    fields = [f[0] for f in sf.fields[1:]]
    i_id = fields.index("HYRIV_ID")
    i_nd = fields.index("NEXT_DOWN")
    recs = []
    for sr in sf.iterShapeRecords():
        r = sr.record
        pts = sr.shape.points
        if not pts:
            continue
        recs.append((int(r[i_id]), int(r[i_nd]), pts[len(pts)//2]))
    sf.close()
    return pd.DataFrame(recs, columns=["hyriv_id", "next_down", "lonlat"])


def run():
    shp = ROOT/"data"/"hydrorivers"/"HydroRIVERS_v10_na_shp"/"HydroRIVERS_v10_na.shp"
    if not shp.exists():
        cands = list((ROOT/"data"/"hydrorivers").rglob("*.shp")) if (ROOT/"data"/"hydrorivers").exists() else []
        if not cands:
            sys.exit(f"river network not found. Download HydroRIVERS_v10_na_shp.zip into data/hydrorivers/")
        shp = cands[0]
    print(f"reading {shp.name}")
    rv = read_reaches(shp)
    print(f"  {len(rv):,} reaches")

    sd = pd.read_parquet(ROOT/"data"/"samples_dist.parquet")
    df = pd.read_parquet(ROOT/"data"/"litho.parquet")
    s = df.merge(sd[["MASTERID", "dist_por_km"]], on="MASTERID", how="inner")
    print(f"  {len(s):,} samples")

    from scipy.spatial import cKDTree
    coords = np.array([p for p in rv.lonlat], dtype=float)
    tree = cKDTree(coords)
    _, idx = tree.query(np.column_stack([s.LONG.to_numpy(), s.LAT.to_numpy()]))
    s["reach"] = rv.hyriv_id.to_numpy()[idx]

    mf = pd.read_csv(ROOT/"data"/"minfile.csv", encoding="utf-8-sig", skipinitialspace=True, low_memory=False)
    mf.columns = [c.strip() for c in mf.columns]
    por = mf[mf.DEPOSIT_TYPE_CODE1.astype(str).str.strip().isin(("L01", "L02", "L03", "L04"))]
    por = por.dropna(subset=["DECIMAL_LATITUDE", "DECIMAL_LONGITUDE"])
    _, didx = tree.query(np.column_stack([por.DECIMAL_LONGITUDE.to_numpy(), por.DECIMAL_LATITUDE.to_numpy()]))
    dep_reaches = rv.hyriv_id.to_numpy()[didx]

    next_down = dict(zip(rv.hyriv_id, rv.next_down))
    downstream = build_downstream(next_down, dep_reaches)
    print(f"  reaches downstream of a deposit: {len(downstream):,}")

    s["downstream"] = s.reach.isin(downstream)
    print(f"  samples on a downstream reach: {s.downstream.sum():,} / {len(s):,}")
    print(f"  of those, within 2 km of a deposit: {(s.downstream & (s.dist_por_km <= 2)).sum():,}")

    s[["MASTERID", "reach", "downstream"]].to_parquet(ROOT/"data"/"catchment.parquet", index=False)
    print("written data/catchment.parquet -- rerun the model with this as the label source")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--run", action="store_true")
    a = ap.parse_args()
    if a.selftest or not a.run:
        selftest()
    if a.run:
        run()
