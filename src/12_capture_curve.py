# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
import sys
import pandas as pd, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

import pathlib
ROOT = pathlib.Path(__file__).resolve().parent.parent
(ROOT / "out").mkdir(exist_ok=True)
(ROOT / "data").mkdir(exist_ok=True)

oof = np.load(str(ROOT / "out" / "oof_loose.npy"))
sd  = pd.read_parquet(str(ROOT / "data" / "samples_dist.parquet"))
df  = pd.read_parquet(str(ROOT / "data" / "litho.parquet"))
s   = df.merge(sd[["MASTERID","dist_por_km"]], on="MASTERID", how="inner")
mf  = pd.read_csv(str(ROOT / "data" / "minfile.csv"), encoding="utf-8-sig", skipinitialspace=True, low_memory=False)
mf.columns=[c.strip() for c in mf.columns]
for c in ("DEPOSIT_TYPE_CODE1","STATUS_DESCRIPTION"): mf[c]=mf[c].astype(str).str.strip()

ok = ~np.isnan(oof)
print("可绘制的样点:", ok.sum(), flush=True)

fig, ax = plt.subplots(figsize=(9, 10.5))
cmap = LinearSegmentedColormap.from_list("p", ["#0d1b2a","#1b4965","#5fa8d3","#f6c85f","#e4572e","#9b2226"])
sc = ax.scatter(s.LONG[ok], s.LAT[ok], c=oof[ok], s=3.2, cmap=cmap, vmin=0, vmax=1, alpha=0.85, linewidths=0)

por = mf[mf.DEPOSIT_TYPE_CODE1.isin(("L01","L02","L03","L04"))].dropna(subset=["DECIMAL_LATITUDE","DECIMAL_LONGITUDE"])
strict = por[por.STATUS_DESCRIPTION.isin(("Producer","Past Producer","Developed Prospect"))]
ax.scatter(por.DECIMAL_LONGITUDE, por.DECIMAL_LATITUDE, s=9, facecolors="none",
           edgecolors="white", linewidths=0.45, alpha=0.55, label=f"Porphyry occurrences (n={len(por)})")
ax.scatter(strict.DECIMAL_LONGITUDE, strict.DECIMAL_LATITUDE, s=26, marker="^",
           facecolors="none", edgecolors="#00e5ff", linewidths=0.9, label=f"Producers / developed (n={len(strict)})")

ax.set_xlim(-139.5, -113.5); ax.set_ylim(47.8, 60.5)
ax.set_xlabel("Longitude (deg)"); ax.set_ylabel("Latitude (deg)")
ax.set_title("Predicted porphyry-Cu prospectivity from stream/lake sediment geochemistry\n"
             "out-of-fold predictions, spatial block CV (1 deg), BC RGS + MINFILE", fontsize=10)
ax.legend(loc="lower left", fontsize=8, framealpha=0.25, facecolor="black", labelcolor="white")
ax.set_facecolor("#08111c")
cb = fig.colorbar(sc, ax=ax, shrink=0.72, pad=0.02); cb.set_label("Predicted probability")
fig.tight_layout()
fig.savefig(str(ROOT / "out" / "map_prospectivity.png"), dpi=160, facecolor="#08111c")
print("已存 map_prospectivity.png", flush=True)

# 捕获曲线
fig2, ax2 = plt.subplots(figsize=(6.2, 4.6))
y = pd.read_parquet(str(ROOT / "out" / "labels.parquet")).y.to_numpy().astype(int)
o = np.argsort(-oof[ok]); yy = y[o]
cum = np.cumsum(yy) / yy.sum()
frac = np.arange(1, len(yy)+1) / len(yy)
ax2.plot(frac*100, cum*100, lw=2, color="#e4572e", label="Model (spatial CV)")
ax2.plot([0,100],[0,100], "--", color="grey", lw=1, label="Random")
for p in (5,10,20):
    k=int(len(yy)*p/100); ax2.plot([p],[cum[k-1]*100], "o", color="#1b4965")
    ax2.annotate(f"{p}% area\n{cum[k-1]*100:.1f}% deposits", (p, cum[k-1]*100),
                 textcoords="offset points", xytext=(8,-14), fontsize=8, color="#1b4965")
ax2.set_xlabel("% of area ranked highest"); ax2.set_ylabel("% of known occurrences captured")
ax2.set_title("Capture curve, porphyry family", fontsize=10)
ax2.legend(fontsize=8); ax2.grid(alpha=0.3)
fig2.tight_layout(); fig2.savefig(str(ROOT / "out" / "capture_curve.png"), dpi=160)
print("已存 capture_curve.png", flush=True)