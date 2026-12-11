# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold


def spatial_folds(X, y, blocks, n_splits: int = 5):
    return GroupKFold(n_splits=n_splits).split(X, y, blocks)


def run_cv(X, y, blocks, spatial: bool = True, n_splits: int = 5, seed: int = 42) -> np.ndarray:
    """Out-of-fold scores. spatial=False exists only to demonstrate how much it inflates."""
    X = np.ascontiguousarray(X, dtype=np.float32)
    oof = np.zeros(len(y))
    it = (GroupKFold(n_splits=n_splits).split(X, y, blocks) if spatial
          else StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(X, y))
    for tr, te in it:
        m = HistGradientBoostingClassifier(
            learning_rate=0.06, max_iter=250, max_leaf_nodes=31, min_samples_leaf=40,
            l2_regularization=1.0, class_weight="balanced", random_state=seed)
        m.fit(X[tr], y[tr])
        oof[te] = m.predict_proba(X[te])[:, 1]
    return oof


def capture_rate(y, score, frac: float = 0.10) -> float:
    """Fraction of positives inside the highest-scoring `frac` of the area.
    Accuracy is meaningless when positives are 3% of the data."""
    y = np.asarray(y); o = np.argsort(-np.asarray(score))
    k = int(len(y) * frac)
    return float(y[o[:k]].sum() / y.sum())


def bootstrap_ci(y, score, blocks, n: int = 1000, seed: int = 42) -> dict:
    """Resample spatial blocks, not samples: samples inside a block are correlated."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y); score = np.asarray(score); blocks = np.asarray(blocks)
    uniq = np.unique(blocks)
    idx = {b: np.where(blocks == b)[0] for b in uniq}
    aucs, caps = [], []
    for _ in range(n):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        i = np.concatenate([idx[b] for b in pick])
        if y[i].sum() < 10 or y[i].sum() == len(i):
            continue
        aucs.append(roc_auc_score(y[i], score[i]))
        caps.append(capture_rate(y[i], score[i]))
    return {
        "auc": float(roc_auc_score(y, score)),
        "auc_ci": (float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))),
        "cap10": float(capture_rate(y, score)),
        "cap10_ci": (float(np.percentile(caps, 2.5)), float(np.percentile(caps, 97.5))),
    }
