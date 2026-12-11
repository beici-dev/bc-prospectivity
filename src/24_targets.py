# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
import sys
import pathlib
ROOT = pathlib.Path(r"<local-path>")
(ROOT/"out").mkdir(exist_ok=True)
import pandas as pd, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

score = np.load(ROOT/"out"/"holdout_score.npy")
sd = pd.read_parquet(ROOT/"data"/"samples_dist.parquet")
df = pd.read_parquet(ROOT/"data"/"litho.parquet")
s  = df.merge(sd[["MASTERID","dist_por_km"]], on="MASTERID", how="inner")
mf = pd.read_csv(ROOT/"data"/"minfile.csv", encoding="utf-8-sig", skipinitialspace=True, low_memory=False)
mf.columns=[c.strip() for c in mf.columns]
for c in ("DEPOSIT_TYPE_CODE1",): mf[c]=mf[c].astype(str).str.strip()
por = mf[mf.DEPOSIT_TYPE_CODE1.isin(("L01","L02","L03","L04"))].dropna(subset=["DECIMAL_LATITUDE","DECIMAL_LONGITUDE"])

d = s.dist_por_km.to_numpy()
far = d >= 10                          # 离任何已知斑岩矿点 >= 10 km
print(f"远离已知矿点的样点: {far.sum()}", flush=True)

thr = np.percentile(score[far], 95)    # 在这些样点里取分数最高的 5%
hot = far & (score >= thr)
print(f"高值且远离已知矿点: {hot.sum()}", flush=True)

# 简单聚类：0.35 度网格
cell = 0.35
g = pd.DataFrame({"lat": s.LAT[hot], "lon": s.LONG[hot], "score": score[hot]})
g["cy"] = (g.lat/cell).astype(int); g["cx"] = (g.lon/cell).astype(int)
cl = g.groupby(["cy","cx"]).agg(n=("score","size"), lat=("lat","mean"), lon=("lon","mean"),
                                smax=("score","max"), smean=("score","mean")).reset_index()
cl = cl[cl.n >= 5].sort_values("smean", ascending=False)
print(f"\n候选区（>=5 个高值样点）: {len(cl)} 个", flush=True)
print("\n=== 前 15 个候选区 ===", flush=True)
print(f"{'序号':<4}{'纬度':<9}{'经度':<10}{'样点数':<7}{'平均分':<8}{'最高分':<8}", flush=True)
for i, r in enumerate(cl.head(15).itertuples(), 1):
    print(f"{i:<4}{r.lat:8.2f} {r.lon:8.2f}  {r.n:<7}{r.smean:7.3f} {r.smax:8.3f}", flush=True)
cl.to_csv(ROOT/"out"/"candidate_areas.csv", index=False, encoding="utf-8-sig")

# 出图
fig, ax = plt.subplots(figsize=(8.6, 10.2))
cmap = LinearSegmentedColormap.from_list("p", ["#0d1b2a","#1b4965","#5fa8d3","#f6c85f","#e4572e"])
ax.scatter(s.LONG, s.LAT, c=score, s=2.4, cmap=cmap, vmin=0, vmax=1, alpha=0.55, linewidths=0)
ax.scatter(por.DECIMAL_LONGITUDE, por.DECIMAL_LATITUDE, s=7, facecolors="none",
           edgecolors="white", linewidths=0.35, alpha=0.45, label="Known porphyry occurrences")
ax.scatter(cl.lon, cl.lat, s=cl.n*3.2, facecolors="none", edgecolors="#00ffa3",
           linewidths=1.4, label=f"Candidate areas ({len(cl)})")
for i, r in enumerate(cl.head(10).itertuples(), 1):
    ax.annotate(str(i), (r.lon, r.lat), color="#00ffa3", fontsize=7.5,
                xytext=(4,4), textcoords="offset points")
ax.set_xlim(-139.5,-113.5); ax.set_ylim(47.8,60.3)
ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude"); ax.set_facecolor("#08111c")
ax.legend(loc="lower left", fontsize=8, framealpha=0.3, facecolor="black", labelcolor="white")
fig.suptitle("Where the model would look next", fontsize=13, color="white", y=0.965)
fig.text(0.5, 0.938, "scores from a model that never saw the 195 real deposits | green = high score, >10 km from any known occurrence",
         ha="center", fontsize=7.2, color="#9fb3c8")
fig.savefig(ROOT/"figures"/"prospective_targets.png", dpi=160, facecolor="#08111c", bbox_inches="tight")
print("\n已存 figures/prospective_targets.png", flush=True)