# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
import sys
import pandas as pd, numpy as np
import matplotlib; matplotlib.use("Agg")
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

fig, ax = plt.subplots(figsize=(8.6, 10.2))
cmap = LinearSegmentedColormap.from_list("p", ["#0d1b2a","#1b4965","#5fa8d3","#f6c85f","#e4572e","#9b2226"])
sc = ax.scatter(s.LONG[ok], s.LAT[ok], c=oof[ok], s=3.0, cmap=cmap, vmin=0, vmax=1, alpha=0.85, linewidths=0)
por = mf[mf.DEPOSIT_TYPE_CODE1.isin(("L01","L02","L03","L04"))].dropna(subset=["DECIMAL_LATITUDE","DECIMAL_LONGITUDE"])
strict = por[por.STATUS_DESCRIPTION.isin(("Producer","Past Producer","Developed Prospect"))]
ax.scatter(por.DECIMAL_LONGITUDE, por.DECIMAL_LATITUDE, s=8, facecolors="none",
           edgecolors="white", linewidths=0.4, alpha=0.5, label=f"All porphyry occurrences ({len(por)})")
ax.scatter(strict.DECIMAL_LONGITUDE, strict.DECIMAL_LATITUDE, s=24, marker="^",
           facecolors="none", edgecolors="#00e5ff", linewidths=0.85, label=f"Producer / developed ({len(strict)})")
ax.set_xlim(-139.5,-113.5); ax.set_ylim(47.8,60.3)
ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
ax.legend(loc="lower left", fontsize=8, framealpha=0.3, facecolor="black", labelcolor="white")
ax.set_facecolor("#08111c")
fig.suptitle("Porphyry-Cu prospectivity, British Columbia", fontsize=13, color="white", y=0.965)
fig.text(0.5, 0.938, "out-of-fold predictions | spatial block CV (1 deg) | 65,008 RGS samples + 15,142 MINFILE occurrences",
         ha="center", fontsize=7.5, color="#9fb3c8")
cb = fig.colorbar(sc, ax=ax, shrink=0.66, pad=0.02); cb.set_label("Predicted probability", color="white")
cb.ax.yaxis.set_tick_params(color="white"); plt.setp(plt.getp(cb.ax.axes,"yticklabels"), color="white")
fig.savefig(str(ROOT / "out" / "map_prospectivity.png"), dpi=160, facecolor="#08111c", bbox_inches="tight")
print("map fixed", flush=True)