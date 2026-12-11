# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
"""One-file reproduction of the headline numbers.

    python src/99_reproduce.py

Prints the table the README quotes. Needs data/ and, for the catchment rows,
data/catchment.parquet (produced by src/31_catchment_labels.py).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from prospectivity import (load_samples, load_occurrences, distance_to_nearest,
                          select_one_method_per_element, impute_detection_limits,
                          log_transform, run_cv, capture_rate, bootstrap_ci)

PORPHYRY = ("L01", "L02", "L03", "L04")
ROOT = pathlib.Path(__file__).resolve().parent.parent


def main():
    s = load_samples()
    s = s[s.TYPE2.isin(["STRM", "LAKE"])].dropna(subset=["LAT", "LONG"]).reset_index(drop=True)
    occ = load_occurrences()
    por = occ[occ.DEPOSIT_TYPE_CODE1.isin(PORPHYRY)].dropna(subset=["DECIMAL_LATITUDE", "DECIMAL_LONGITUDE"])
    print(f"samples {len(s):,}   porphyry occurrences {len(por):,}")

    d = distance_to_nearest(s.LAT, s.LONG, por.DECIMAL_LATITUDE, por.DECIMAL_LONGITUDE)
    cols = select_one_method_per_element(s)
    X = log_transform(impute_detection_limits(s, cols))
    print(f"elements {len(cols)}")

    ct_path = ROOT / "data" / "catchment.parquet"
    catch = pd.read_parquet(ct_path) if ct_path.exists() else None
    if catch is not None:
        s = s.merge(catch[["MASTERID", "downstream"]], on="MASTERID", how="left")
        dn = s.downstream.fillna(False).to_numpy()
    else:
        dn = np.zeros(len(s), bool)
        print("(catchment.parquet missing -- run src/30..31 to get the second row)")

    rows = []
    for name, pos, neg in [
        ("within 2 km",  d <= 2,        (d >= 10) & (~dn)),
        ("downstream <=5 km", dn & (d <= 5), (d >= 10) & (~dn)),
    ]:
        keep = pos | neg
        y = pos[keep].astype(int)
        if y.sum() < 100:
            continue
        blocks = (np.floor(s.LAT.values[keep]).astype(int).astype(str) + "_" +
                  np.floor(s.LONG.values[keep]).astype(int).astype(str))
        Xk = X[cols].to_numpy(np.float32)[keep]
        oof = run_cv(Xk, y, blocks, spatial=True)
        ci = bootstrap_ci(y, oof, blocks, n=400)
        rows.append((name, int(y.sum()), ci["auc"], ci["auc_ci"], ci["cap10"], ci["cap10_ci"]))

    print()
    print(f"{'label':24}{'positives':>10}{'AUC':>8}   {'95% CI':>16}{'top-10%':>9}")
    for name, n, a, ci, c, cci in rows:
        print(f"{name:24}{n:10,}{a:8.3f}   [{ci[0]:.3f}, {ci[1]:.3f}]{c*100:8.1f}%")

    # the number that matters
    keep = (d <= 2) | ((d >= 10) & (~dn))
    y = (d <= 2)[keep].astype(int)
    blocks = (np.floor(s.LAT.values[keep]).astype(int).astype(str) + "_" +
              np.floor(s.LONG.values[keep]).astype(int).astype(str))
    naive = run_cv(X[cols].to_numpy(np.float32)[keep], y, blocks, spatial=False)
    print()
    print(f"random split (the wrong way): AUC {roc(y, naive):.3f}  capture {capture_rate(y, naive)*100:.1f}%")
    hold = pathlib.Path(__file__).resolve().parent.parent / "out" / "holdout.parquet"
    if hold.exists():
        import pandas as _pd
        h = _pd.read_parquet(hold)
        yh = (h.md_km <= 2).astype(int).to_numpy()
        order = np.argsort(-h.score.to_numpy())
        k = int(len(yh) * 0.10)
        cap = yh[order[:k]].sum() / yh.sum()
        lift = yh[order[:k]].mean() / yh.mean()
        print(f"true holdout (withheld deposits): capture {cap*100:.1f}%  lift {lift:.1f}x")
    else:
        print("true holdout: run src/44_holdout.py first -- see RESULTS.md")


def roc(y, score):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(y, score)


if __name__ == "__main__":
    main()
