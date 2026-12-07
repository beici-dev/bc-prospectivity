"""One-file reproduction of the headline numbers.

    python src/99_reproduce.py

Prints the table that the README quotes, and nothing else. Everything it needs
comes from the library in src/prospectivity, so if this file runs, the library works.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np
from prospectivity import (load_samples, load_occurrences, distance_to_nearest,
                          select_one_method_per_element, impute_detection_limits,
                          log_transform, run_cv, capture_rate, bootstrap_ci)

PORPHYRY = ("L01", "L02", "L03", "L04")
STRICT = ("Producer", "Past Producer", "Developed Prospect")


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

    keep = (d <= 2) | (d >= 10)
    y = np.where(d <= 2, 1, 0)[keep].astype(int)
    blocks = (np.floor(s.LAT.values[keep]).astype(int).astype(str) + "_" +
              np.floor(s.LONG.values[keep]).astype(int).astype(str))
    Xk = X[cols].to_numpy(np.float32)[keep]
    print(f"labelled {keep.sum():,}   positives {int(y.sum()):,}   blocks {len(np.unique(blocks))}")

    oof = run_cv(Xk, y, blocks, spatial=True)
    naive = run_cv(Xk, y, blocks, spatial=False)
    ci = bootstrap_ci(y, oof, blocks, n=600)

    print()
    print(f"{'':28}{'AUC':>8}{'top-10%':>10}")
    print(f"{'spatial block CV':28}{ci['auc']:8.3f}{ci['cap10']*100:9.1f}%")
    print(f"{'  95% CI':28}{ci['auc_ci'][0]:8.3f}{ci['cap10_ci'][0]*100:9.1f}%")
    print(f"{'':28}{ci['auc_ci'][1]:8.3f}{ci['cap10_ci'][1]*100:9.1f}%")
    print(f"{'random CV (the wrong way)':28}{roc_auc_placeholder(naive, y):8.3f}{capture_rate(y, naive)*100:9.1f}%")
    print()
    print(f"inflation from random splits: {roc_auc_placeholder(naive, y) - ci['auc']:+.3f} AUC")


def roc_auc_placeholder(score, y):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(y, score)


if __name__ == "__main__":
    main()
