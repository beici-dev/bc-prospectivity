# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
import pathlib
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
DATA = ROOT / "data"


def load_samples(parquet: str = "litho.parquet") -> pd.DataFrame:
    """Lithogeochemistry table as delivered by BCGS GeoFile 2020-08."""
    return pd.read_parquet(DATA / parquet)


def load_occurrences() -> pd.DataFrame:
    df = pd.read_csv(DATA / "minfile.csv", encoding="utf-8-sig", skipinitialspace=True, low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    for c in ("DEPOSIT_TYPE_CODE1", "STATUS_DESCRIPTION"):
        if c in df.columns:
            df[c] = df[c].astype(str).str.strip()
    return df


def distance_to_nearest(lat, lon, olat, olon) -> np.ndarray:
    """Great-circle distance in km from every sample to every occurrence, min reduced.

    Loops over occurrences in Python rather than broadcasting: 1e3 occurrences x 6e4
    samples is small enough that clarity wins.
    """
    lat = np.asarray(lat, float); lon = np.asarray(lon, float)
    out = np.full(lat.shape, np.inf)
    for a, b in zip(np.asarray(olat, float), np.asarray(olon, float)):
        p1, p2 = np.radians(lat), np.radians(a)
        h = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon - b) / 2) ** 2
        np.minimum(out, 2 * 6371.0 * np.arcsin(np.sqrt(h)), out=out)
    return out
