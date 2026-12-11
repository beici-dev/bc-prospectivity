# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
import sys
import pathlib
ROOT = pathlib.Path(r"<local-path>")
import pandas as pd, numpy as np

score = np.load(ROOT/"out"/"holdout_score.npy")
sd = pd.read_parquet(ROOT/"data"/"samples_dist.parquet")
df = pd.read_parquet(ROOT/"data"/"litho.parquet")
s  = df.merge(sd[["MASTERID","dist_por_km"]], on="MASTERID", how="inner")
d = s.dist_por_km.to_numpy()

for gap in (10, 25, 50):
    far = d >= gap
    if far.sum() < 100: continue
    thr = np.percentile(score[far], 95)
    hot = far & (score >= thr)
    g = pd.DataFrame({"lat": s.LAT[hot], "lon": s.LONG[hot], "score": score[hot]})
    cell = 0.35
    g["cy"]=(g.lat/cell).astype(int); g["cx"]=(g.lon/cell).astype(int)
    cl = g.groupby(["cy","cx"]).agg(n=("score","size"), lat=("lat","mean"), lon=("lon","mean"),
                                    smean=("score","mean")).reset_index()
    cl = cl[cl.n >= 5]
    print(f"距最近已知矿点 >= {gap:2d} km:  高值样点 {hot.sum():5d}   候选区 {len(cl):4d}", flush=True)
    if gap == 25:
        cl25 = cl.sort_values("smean", ascending=False)
print("\n=== 离已知矿点 >= 25 km 的前 12 个候选区 ===", flush=True)
print(f"{'序号':<4}{'纬度':<9}{'经度':<10}{'样点':<6}{'平均分':<8}", flush=True)
for i, r in enumerate(cl25.head(12).itertuples(), 1):
    print(f"{i:<4}{r.lat:8.2f} {r.lon:8.2f}  {r.n:<6}{r.smean:7.3f}", flush=True)
cl25.to_csv(ROOT/"out"/"candidate_areas_25km.csv", index=False, encoding="utf-8-sig")

# 这些地方在哪个图幅
mf = pd.read_csv(ROOT/"data"/"minfile.csv", encoding="utf-8-sig", skipinitialspace=True, low_memory=False)
print(f"\n提示：这些坐标需要和地质图、路网、保护区叠合才能判断是否真的可作业。", flush=True)