"""Offline proof that the label-free window features carry predictive information (BGL only).

Target: a labelled incident starts in the next k windows. Strict chronological split
(first 65 % train), class_weight="balanced". Compared with the any-error baseline
(flag when the current window has a severe record). Never used by the live pipeline.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from logpulse.features.window_features import FEATURE_COLS


def bgl_proof(feat: pd.DataFrame, incidents: list[dict], minutes: int, k: int = 3, train_ratio: float = 0.65,
              threshold: float = 0.5) -> dict:
    grid = pd.DatetimeIndex(feat["window"])
    n = len(grid)
    starts = np.zeros(n, dtype=bool)
    for i in incidents:
        pos = grid.searchsorted(i["start"].floor(f"{minutes}min"))
        if pos < n:
            starts[pos] = True
    y = np.zeros(n, dtype=int)
    for j in range(1, k + 1):
        y[:-j] |= starts[j:]
    cols = [c for c in FEATURE_COLS if c in feat.columns]
    X = np.log1p(np.maximum(feat[cols].fillna(0).to_numpy(dtype=float), 0))
    split = int(n * train_ratio)
    if split < 10 or len(set(y[:split])) < 2 or len(set(y[split:])) < 2:
        return {"available": False, "reason": "not enough labelled incident starts on both sides of the split"}
    sc = StandardScaler().fit(X[:split])
    clf = LogisticRegression(class_weight="balanced", max_iter=1000).fit(sc.transform(X[:split]), y[:split])
    p = clf.predict_proba(sc.transform(X[split:]))[:, 1]
    yt = y[split:]
    base = (feat["n_severe"].to_numpy()[split:] > 0).astype(int)
    return {
        "available": True,
        "target": f"incident starts within next {k} windows",
        "train_windows": split, "test_windows": n - split, "test_positives": int(yt.sum()),
        "model": {"roc_auc": round(float(roc_auc_score(yt, p)), 4), "threshold": threshold,
                  "precision": round(float(precision_score(yt, p >= threshold, zero_division=0)), 4),
                  "recall": round(float(recall_score(yt, p >= threshold, zero_division=0)), 4)},
        "any_error_baseline": {"roc_auc": round(float(roc_auc_score(yt, base)), 4),
                               "precision": round(float(precision_score(yt, base, zero_division=0)), 4),
                               "recall": round(float(recall_score(yt, base, zero_division=0)), 4)},
        "top_features": sorted(zip(cols, clf.coef_[0].round(3).tolist()), key=lambda x: -abs(x[1]))[:5],
    }
