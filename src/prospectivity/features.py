# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
import re
import numpy as np
import pandas as pd

_PATTERN = re.compile(r"^[A-Za-z]{1,3}_(ICP|INA|AAS|FA|NAD|ISE|GRV|LIF)_")


def element_columns(df) -> list:
    """Analytical columns only. Coordinates and site observations are excluded on purpose."""
    return [c for c in df.columns if _PATTERN.match(c)]


def select_one_method_per_element(df, min_samples: int = 12000, max_censored: float = 0.70) -> list:
    """The same element is often measured two to four ways. Keep the method that
    detects most of its samples, drop elements that are censored almost everywhere."""
    rows = []
    for c in element_columns(df):
        v = pd.to_numeric(df[c], errors="coerce")
        n = v.notna().sum()
        if n < min_samples:
            continue
        rows.append((c, c.split("_")[0], (v < 0).sum() / max(n, 1)))
    prof = pd.DataFrame(rows, columns=["col", "elem", "cens"])
    best = prof.sort_values("cens").groupby("elem").head(1)
    return best[best.cens <= max_censored]["col"].tolist()


def impute_detection_limits(df, cols) -> pd.DataFrame:
    """Negative values encode 'below detection limit', absolute value is that limit.
    Replace with half the limit. Note this only applies to analytical columns --
    a negative longitude is west, not censored."""
    out = pd.DataFrame(index=df.index)
    for c in cols:
        v = pd.to_numeric(df[c], errors="coerce").astype(float)
        neg = v < 0
        if neg.any():
            v = v.where(~neg, v[neg].abs().median() / 2.0)
        out[c] = v
    return out


def log_transform(df) -> pd.DataFrame:
    return np.log(df.where(df > 0))
