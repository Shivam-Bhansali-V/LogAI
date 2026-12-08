"""Agent 2 (Detector): Doctor — rolling robust z-score + IsolationForest across any dataset."""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from logpulse.config import load_config
from logpulse.logger import get_logger
from logpulse.runmeta import window_minutes
from logpulse.state import Finding
from logpulse.features.window_features import FEATURE_COLS

log = get_logger("doctor")

BASELINE_HOURS = 24

ZSCORE_FEATURES = {
    "n_lines": 1.0,
    "n_severe": 1.0,
    "severe_rate": 0.04,
    "n_new_events": 1.0,
    "n_retries_timeouts": 1.0,
    "event_entropy": 0.2,
}


def compute_baseline_windows(n_windows: int, minutes: int) -> int:
    """Adapt rolling baseline length to dataset span (up to 24h on multi-day logs)."""
    full_24h = max(4, int(BASELINE_HOURS * 60 / max(1, minutes)))
    if n_windows >= full_24h * 3:
        return full_24h
    return max(2, min(full_24h, max(2, n_windows // 5)))


def rolling_zscores(feat: pd.DataFrame, base_n: int):
    """Robust rolling z-score using shifted past windows only (no leakage)."""
    z = pd.DataFrame(index=feat.index)
    med = pd.DataFrame(index=feat.index)
    min_p = max(1, base_n // 4)
    for col, floor in ZSCORE_FEATURES.items():
        if col not in feat.columns:
            continue
        past = feat[col].shift(1)
        roll = past.rolling(base_n, min_periods=min_p)
        median = roll.median()
        mad = roll.apply(lambda x: np.median(np.abs(x - np.median(x))), raw=True)
        scale = np.maximum(1.4826 * mad, floor)
        z[col] = (feat[col] - median) / scale
        med[col] = median
    return z, med


def _infer_anomaly_type(row: pd.Series, z_row: pd.Series) -> str:
    if z_row.get("n_severe", 0) >= 2.0 or z_row.get("severe_rate", 0) >= 2.0 or row.get("severe_rate", 0) >= 0.25:
        return "error_spike"
    if z_row.get("n_new_events", 0) >= 2.0 or row.get("n_rare_events", 0) >= 3:
        return "rare_template_burst"
    return "volume_shift"


def run_doctor(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    dcfg = cfg["doctor"]
    start = time.time()

    feat = pd.read_parquet(cfg["paths"]["features"]).set_index("window")
    minutes = window_minutes(cfg)
    base_n = compute_baseline_windows(len(feat), minutes)

    z, med = rolling_zscores(feat, base_n)
    z_max = z.max(axis=1).fillna(0)
    flag_z = z_max > dcfg["z_threshold"]

    use_cols = [c for c in FEATURE_COLS if c in feat.columns]
    X = np.log1p(np.maximum(feat[use_cols].to_numpy(dtype=float), 0.0))
    if len(feat) >= 5:
        forest = IsolationForest(
            n_estimators=dcfg["n_estimators"],
            contamination=min(0.25, max(0.01, float(dcfg["contamination"]))),
            random_state=dcfg["random_seed"],
        )
        flag_if = pd.Series(forest.fit_predict(X) == -1, index=feat.index)
        iso_score = pd.Series(-forest.score_samples(X), index=feat.index)
    else:
        flag_if = pd.Series(False, index=feat.index)
        iso_score = pd.Series(0.0, index=feat.index)

    flagged = flag_z | flag_if
    if len(flagged) > base_n + 2:
        flagged.iloc[:base_n] = False

    member = flagged | (flagged.shift(1, fill_value=False) & flagged.shift(-1, fill_value=False))
    score = 0.5 * z_max.rank(pct=True) + 0.5 * iso_score.rank(pct=True)

    run_id = (member != member.shift()).cumsum()
    findings: list[Finding] = []
    for _, windows in run_id[member].groupby(run_id[member]):
        idx = windows.index
        peak = score.loc[idx].idxmax()

        detectors = []
        if flag_z.loc[idx].any():
            detectors.append("zscore")
        if flag_if.loc[idx].any():
            detectors.append("iforest")

        reasons = []
        for col, val in z.loc[peak].sort_values(ascending=False).head(3).items():
            if val > dcfg["z_threshold"]:
                reasons.append(
                    f"{col} = {feat.loc[peak, col]:g} vs normal {med.loc[peak, col]:g} (robust z {val:.1f})"
                )
        if flag_if.loc[peak]:
            reasons.append("unusual multivariate window profile (isolation forest)")
        if not reasons:
            reasons.append("sustained adjacent anomaly episode")

        anomaly_type = _infer_anomaly_type(feat.loc[peak], z.loc[peak])
        reasons.insert(0, f"type: {anomaly_type}")

        mp, share = feat.loc[peak, "top_midplane"], feat.loc[peak, "top_midplane_share"]
        scope = str(mp) if (share >= 0.45 and mp != "none") else "system-wide"

        findings.append(
            Finding(
                window_start=str(idx[0]),
                window_end=str(idx[-1] + pd.Timedelta(minutes=minutes)),
                scope=scope,
                score=round(float(score.loc[idx].max()), 4),
                detectors=detectors,
                reasons=reasons,
                peak_window=str(peak),
            )
        )

    findings.sort(key=lambda f: -f.score)
    with open(cfg["paths"]["candidates"], "w", encoding="utf-8") as f:
        json.dump([x.to_dict() for x in findings], f, indent=2)

    summary = {
        "agent": "doctor",
        "windows": int(len(feat)),
        "baseline_windows": int(base_n),
        "windows_flagged": int(member.sum()),
        "candidates": len(findings),
        "seconds": round(time.time() - start, 1),
    }
    log.info(f"Done: {summary}")
    return summary


if __name__ == "__main__":
    run_doctor()
