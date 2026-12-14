# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
#
# The prospectivity map. Rebuilt for print: white ground, a perceptually uniform colormap, no
# title baked into the image, and markers sized to survive being scaled to a column width.
#
# The previous version used a custom blue-to-red ramp on a near-black background. That combination
# fails three ways at once: it is not perceptually ordered, so equal steps in probability do not
# look equal; it is unreadable for a deuteranope; and it prints as a page of toner.
import pathlib
import sys

import numpy as np
import pandas as pd
import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import figstyle
from figstyle import SEQ, INK, MUTED
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parent.parent
(ROOT / "out").mkdir(exist_ok=True)
(ROOT / "figures").mkdir(exist_ok=True)

oof = np.load(str(ROOT / "out" / "oof_loose.npy"))
sd = pd.read_parquet(str(ROOT / "data" / "samples_dist.parquet"))
df = pd.read_parquet(str(ROOT / "data" / "litho.parquet"))
s = df.merge(sd[["MASTERID", "dist_por_km"]], on="MASTERID", how="inner")
mf = pd.read_csv(str(ROOT / "data" / "minfile.csv"), encoding="utf-8-sig",
                 skipinitialspace=True, low_memory=False)
mf.columns = [c.strip() for c in mf.columns]
for c in ("DEPOSIT_TYPE_CODE1", "STATUS_DESCRIPTION"):
    mf[c] = mf[c].astype(str).str.strip()
ok = ~np.isnan(oof)

# A single-column figure at 3.5 in would make 65,000 points a smudge; 4.8 in is the width of a
# two-column journal page and keeps the province recognisable.
fig, ax = plt.subplots(figsize=(4.8, 5.6))

# batlow is perceptually uniform and monotone in lightness, so it stays ordered in greyscale and
# for colour-vision deficiency.
sc = ax.scatter(s.LONG[ok], s.LAT[ok], c=oof[ok], s=1.6, cmap=SEQ,
                vmin=0, vmax=1, linewidths=0, rasterized=True)

por = mf[mf.DEPOSIT_TYPE_CODE1.isin(("L01", "L02", "L03", "L04"))].dropna(
    subset=["DECIMAL_LATITUDE", "DECIMAL_LONGITUDE"])
strict = por[por.STATUS_DESCRIPTION.isin(("Producer", "Past Producer", "Developed Prospect"))]

# Open markers on white need a dark edge; the old white-on-black rings disappeared at print size.
ax.scatter(por.DECIMAL_LONGITUDE, por.DECIMAL_LATITUDE, s=4, facecolors="none",
           edgecolors="0.25", linewidths=0.3, alpha=0.55,
           label=f"All porphyry occurrences ({len(por):,})")
ax.scatter(strict.DECIMAL_LONGITUDE, strict.DECIMAL_LATITUDE, s=13, marker="^",
           facecolors="none", edgecolors="#B2182B", linewidths=0.7,
           label=f"Producer or developed ({len(strict)})")

ax.set_xlim(-139.5, -113.5)
ax.set_ylim(47.8, 60.3)
ax.set_xlabel("Longitude (°E)")
ax.set_ylabel("Latitude (°N)")
ax.set_aspect(1.0 / np.cos(np.radians(54)))   # BC sits near 54 N; without this the province stretches
ax.grid(True, color="#b9c0c7", lw=0.35, alpha=0.5)
for spine in ax.spines.values():
    spine.set_linewidth(0.6)

# Open markers on white need a dark edge; the old white-on-black rings disappeared at print size.
ax.legend(loc="lower left", fontsize=6.3, frameon=True, framealpha=0.92,
          facecolor="white", edgecolor="none", borderpad=0.45, handletextpad=0.5,
          labelspacing=0.3)

cb = fig.colorbar(sc, ax=ax, shrink=0.58, pad=0.02, aspect=26)
cb.set_label("Predicted probability")
cb.outline.set_linewidth(0.4)
cb.ax.tick_params(width=0.4, labelsize=6.3)

fig.tight_layout()
for out in (ROOT / "out" / "map_prospectivity.png", ROOT / "figures" / "map_prospectivity.png"):
    fig.savefig(str(out), dpi=400, bbox_inches="tight", facecolor="white")
print(f"map written: figures/map_prospectivity.png  ({(ROOT/'figures'/'map_prospectivity.png').stat().st_size/1024:.0f} KB)", flush=True)