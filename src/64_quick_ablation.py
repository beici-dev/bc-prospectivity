# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
"""Do you have the problem? A 30-second test on public data, then apply it to your own.

    python src/64_quick_ablation.py

Runs on the California housing dataset bundled with scikit-learn. No download, no setup.

The question this answers: when random cross-validation overstates a spatial model's skill, is the cause
autocorrelation in the data, or the ability of the predictors to say *where a sample is*?

The test is to remove the location-encoding columns and see whether the inflation survives.

Result on this data, at 0.5 degree blocks:

    with latitude and longitude     0.968 random, 0.930 spatial   inflation +0.037
    without them                    0.928 random, 0.922 spatial   inflation +0.005

To apply it to your own data, replace `load_my_data()` at the bottom with a function that returns
(X_without_location, X_with_location, y, lat, lon).
"""
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, GroupKFold
from sklearn.metrics import roc_auc_score


def model():
    return HistGradientBoostingClassifier(
        learning_rate=0.08, max_iter=150, max_leaf_nodes=31,
        min_samples_leaf=40, l2_regularization=1.0,
        class_weight="balanced", random_state=42)


def cv_auc(X, y, folds):
    oof = np.zeros(len(y))
    for train, test in folds:
        m = model().fit(X[train], y[train])
        oof[test] = m.predict_proba(X[test])[:, 1]
    return roc_auc_score(y, oof)


def ablation(X_without, X_with, y, lat, lon, block_deg=0.5):
    random_folds = list(StratifiedKFold(5, shuffle=True, random_state=0).split(X_without, y))
    block = (np.floor(lat / block_deg).astype(int).astype(str) + "_"
             + np.floor(lon / block_deg).astype(int).astype(str))
    spatial_folds = list(GroupKFold(n_splits=5).split(X_without, y, block))

    rows = []
    for label, X in (("without location", X_without), ("with location", X_with)):
        random_auc = cv_auc(X, y, random_folds)
        spatial_auc = cv_auc(X, y, spatial_folds)
        rows.append((label, random_auc, spatial_auc, random_auc - spatial_auc))
    return rows, len(np.unique(block))


def load_my_data():
    """Replace this with your own data. Everything else stays the same."""
    frame = fetch_california_housing(as_frame=True).frame
    y = (frame.MedHouseVal > frame.MedHouseVal.quantile(0.80)).astype(int).to_numpy()
    without = frame[["MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population", "AveOccup"]].to_numpy(np.float32)
    with_loc = frame[["MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population", "AveOccup",
                      "Latitude", "Longitude"]].to_numpy(np.float32)
    return without, with_loc, y, frame.Latitude.to_numpy(), frame.Longitude.to_numpy()


if __name__ == "__main__":
    X_without, X_with, y, lat, lon = load_my_data()
    rows, n_blocks = ablation(X_without, X_with, y, lat, lon)
    print(f"{len(y):,} rows, {y.mean()*100:.1f}% positive, {n_blocks} blocks\n")
    print(f"{'':22}{'random CV':>11}{'spatial CV':>12}{'inflation':>12}")
    for label, r, s, gap in rows:
        print(f"{label:22}{r:>11.4f}{s:>12.4f}{gap:>+12.4f}")
    print()
    gap_without = rows[0][3]
    gap_with = rows[1][3]
    if gap_with > 0.02 and gap_without < 0.01:
        print("The inflation is driven by the location columns, not by autocorrelation.")
        print("Removing them makes random CV honest. If you cannot remove them, block your CV.")
    elif gap_without > 0.02:
        print("The inflation survives without location columns: this data has a spatial")
        print("structure the other predictors are proxying for. Block your CV.")
    else:
        print("Little inflation either way on this data.")
