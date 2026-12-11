# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
"""Wilson intervals for the two holdout capture rates.

The manuscript reports 62.7% and 34.2% with intervals. Those intervals have to come from a file like
every other number, or the audit is matching them by coincidence rather than by provenance.
"""
from math import sqrt

import pandas as pd

ROWS = [
    ("in_region_spatial_cv", 876, 1397, "62.7% [60.1, 65.2]", 6.3),
    ("true_holdout_deposits_unseen", 40, 117, "34.2% [26.2, 43.2]", 3.4),
]


def wilson(k, n, z=1.96):
    """Wilson score interval: the right one for a proportion near the middle with small n."""
    p = k / n
    denominator = 1 + z * z / n
    centre = p + z * z / (2 * n)
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre - half) / denominator, (centre + half) / denominator


def main():
    rows = []
    for name, k, n, label, lift in ROWS:
        low, high = wilson(k, n)
        rows.append({"evaluation": name, "captured": k, "samples": n,
                     "capture": round(k / n, 4), "ci_low": round(low, 4),
                     "ci_high": round(high, 4), "lift": lift, "as_written": label})
        print(f"  {name:<32} {k}/{n} = {k/n*100:.1f}%  [{low*100:.1f}, {high*100:.1f}]")
    frame = pd.DataFrame(rows)
    out = pd.DataFrame.from_dict({"evaluation": [r["evaluation"] for r in rows],
                                  "captured": [r["captured"] for r in rows],
                                  "samples": [r["samples"] for r in rows]})
    import pathlib
    path = pathlib.Path(__file__).resolve().parent.parent / "out" / "holdout_intervals.csv"
    frame.to_csv(path, index=False)
    print(f"\n-> {path}")


if __name__ == "__main__":
    main()
