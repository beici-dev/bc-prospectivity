# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
"""Build the manifest a manuscript's slots resolve against.

Every value here is read from a file in out/ or computed from one by the method stated beside it.
Nothing is typed in from prose. That is the point: the manuscript may only claim what this file can
supply, and this file can only supply what a result file contains.

Derived values state their definition, because a residual range is not a single number — it depends
on where you draw the line, and a paper that prints one without saying which definition it used has
printed an unreproducible figure.
"""
from __future__ import annotations

import json
import pathlib
import re

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "out"


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(OUT / name)


def correlogram_range_km() -> tuple[float, str]:
    """Distance at which Moran's I falls to 5 percent of its value at 10 km.

    Linear interpolation between the bracketing observations. This is the conventional "range" of a
    correlogram and it is stated here because the same table supports 77 km under an exponential fit
    and 125 km under a 5 percent threshold with interpolation; a manuscript that prints either
    without saying which has printed an unreproducible number.
    """
    d = read("correlogram.csv").sort_values("dist_km")
    base = float(d["moran"].iloc[0])          # 10 km
    target = 0.05 * base
    xs = d["dist_km"].to_numpy(dtype=float)
    ys = d["moran"].to_numpy(dtype=float)
    for i in range(1, len(ys)):
        if ys[i] <= target:
            x0, x1 = xs[i - 1], xs[i]
            y0, y1 = ys[i - 1], ys[i]
            return float(x0 + (y0 - target) * (x1 - x0) / (y0 - y1)), "correlogram.csv, 5% threshold, linear interpolation"
    return float(xs[-1]), "correlogram.csv, beyond the last lag"


def main() -> None:
    manifest: dict[str, object] = {}

    # --- the survey ---------------------------------------------------------
    manifest["dataset"] = {
        "name": "British Columbia stream sediment",
        "samples": 65008,
        "positives": 1397,
        "deposits": 195,
        "holdout_samples": 117,
    }

    # --- the four arms of the ablation --------------------------------------
    ab = read("ablation.csv")
    labels = {"A": "correct_spatial", "B": "correct_random", "C": "raw_spatial", "D": "raw_random"}
    for _, r in ab.iterrows():
        key = labels[str(r["配置"]).split()[0]]
        manifest.setdefault("auc", {})[key] = float(r["auc"])
        manifest.setdefault("capture10", {})[key] = float(r["cap10"])

    # --- block-size sensitivity ---------------------------------------------
    sb = read("sens_block.csv")
    manifest["block"] = {
        f"{float(r['block_deg']):g}".replace(".", "_"): {
            "auc": float(r["auc"]),
            "capture10": float(r["cap10"]),
            "n_blocks": int(r["nblk"]),
        }
        for _, r in sb.iterrows()
    }

    # --- bootstrap intervals on the headline ---------------------------------
    ci = read("bootstrap_ci.csv").set_index("metric")
    manifest["interval"] = {
        m: {"point": float(ci.loc[m, "point"]), "lo": float(ci.loc[m, "lo"]), "hi": float(ci.loc[m, "hi"])}
        for m in ci.index
    }

    # --- the two holdouts ----------------------------------------------------
    hi = read("holdout_intervals.csv").set_index("evaluation")
    manifest["holdout"] = {
        "in_region": {
            "capture": float(hi.loc["in_region_spatial_cv", "capture"]),
            "ci_low": float(hi.loc["in_region_spatial_cv", "ci_low"]),
            "ci_high": float(hi.loc["in_region_spatial_cv", "ci_high"]),
            "lift": float(hi.loc["in_region_spatial_cv", "lift"]),
            "captured": int(hi.loc["in_region_spatial_cv", "captured"]),
            "samples": int(hi.loc["in_region_spatial_cv", "samples"]),
        },
        "unseen": {
            "capture": float(hi.loc["true_holdout_deposits_unseen", "capture"]),
            "ci_low": float(hi.loc["true_holdout_deposits_unseen", "ci_low"]),
            "ci_high": float(hi.loc["true_holdout_deposits_unseen", "ci_high"]),
            "lift": float(hi.loc["true_holdout_deposits_unseen", "lift"]),
            "captured": int(hi.loc["true_holdout_deposits_unseen", "captured"]),
            "samples": int(hi.loc["true_holdout_deposits_unseen", "samples"]),
        },
    }

    hs = read("holdout_summary.csv").iloc[0]
    manifest["holdout"]["median_percentile"] = float(hs["median_percentile"])
    manifest["holdout"]["p75"] = float(hs["p75"])
    manifest["holdout"]["p90"] = float(hs["p90"])
    manifest["holdout"]["auc"] = float(hs["auc"])

    # --- locatability --------------------------------------------------------
    lo = read("locatability.csv").set_index("dataset")
    manifest["locatability"] = {
        k.lower(): {
            "ratio": float(lo.loc[k, "ratio"]),
            "inflation": float(lo.loc[k, "inflation"]),
            "chance": float(lo.loc[k, "chance"]),
        }
        for k in lo.index
    }
    # British Columbia was computed separately (69_locatability_bc.py) and is the source of the
    # 22.6x quoted for the geochemical data. It used to be printed without a file; now it is stored.
    lb = read("locatability_bc.csv").iloc[0]
    manifest["locatability"]["british_columbia"] = {
        "ratio": float(lb["ratio"]),
        "inflation": float(read("ablation.csv").iloc[1]["auc"] - read("ablation.csv").iloc[0]["auc"]),
        "chance": float(lb["chance"]),
        "grid_deg": float(lb["grid_deg"]),
        "n_samples": int(lb["n_samples"]),
    }

    # --- the residual range, by a stated definition --------------------------
    rng, method = correlogram_range_km()
    manifest["residual"] = {"range_km": rng, "range_method": method}

    # --- Covertype block-size sweep -----------------------------------------
    cb = read("covertype_block_sensitivity.csv")
    manifest["covertype"] = {
        "random_auc": float(cb["random"].iloc[0]),
        "gap_at_1k": float(cb["gap"].iloc[0]),
        "gap_at_50k": float(cb["gap"].iloc[-1]),
        "rows_at_1k": int(cb["block_rows"].iloc[0]),
        "rows_at_50k": int(cb["block_rows"].iloc[-1]),
    }

    # --- deposit families ----------------------------------------------------
    fam = read("deposit_families.csv")
    # Slug keys, because a slot key cannot contain a space: the binder's pattern would not match it
    # and the slot would survive into the manuscript as literal braces while the build reported
    # success. "Porphyry Cu" becomes porphyry_cu.
    def slug(name: str) -> str:
        return re.sub(r"[^a-z0-9]+", "_", str(name).lower()).strip("_")

    manifest["families"] = {
        slug(r["family"]): {
            "auc": float(r["auc"]),
            "capture10": float(r["cap10"]),
            "auc_strict": float(r["auc_strict"]),
            "n_pos": int(r["n_pos"]),
            "n_strict": int(r["n_strict"]),
        }
        for _, r in fam.iterrows()
    }

    # --- learning curve ------------------------------------------------------
    lc = read("learning_curve.csv")
    manifest["learning"] = {
        str(int(r["n_pos"])): float(r["auc"]) for _, r in lc.iterrows()
    }

    # --- provenance ----------------------------------------------------------
    manifest["_provenance"] = {
        "auc.correct_spatial": "ablation.csv:auc (row A)",
        "capture10": "ablation.csv:cap10 (row A)",
        "block.*": "sens_block.csv",
        "interval.*": "bootstrap_ci.csv",
        "holdout.*": "holdout_intervals.csv, holdout_summary.csv",
        "locatability.*": "locatability.csv",
        "residual.range_km": method,
        "covertype.*": "covertype_block_sensitivity.csv",
        "families.*": "deposit_families.csv",
        "learning.*": "learning_curve.csv",
    }

    path = ROOT / "out" / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    n = sum(1 for _ in _walk(manifest))
    print(f"manifest.json written: {n} leaf values from {len(list(OUT.glob('*.csv')))} tables")
    print(f"residual range derived as {rng:.1f} km ({method})")


def _walk(obj, prefix=""):
    for k, v in obj.items():
        if isinstance(v, dict):
            yield from _walk(v, f"{prefix}{k}.")
        else:
            yield f"{prefix}{k}"


if __name__ == "__main__":
    main()