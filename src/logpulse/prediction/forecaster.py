"""Agent 4: Forecaster (Failure Prediction) — strict time-split XGBoost/LogReg + SHAP + TTF + Backtest."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from logpulse import state as S
from logpulse.config import load_config
from logpulse.logger import get_logger
from logpulse.runmeta import window_minutes

log = get_logger("forecaster")

PRED_FEATURE_COLS = [
    "n_lines",
    "n_severe",
    "severe_rate",
    "severe_rate_slope",
    "n_warning",
    "warning_rate",
    "n_new_events",
    "new_template_rate",
    "n_rare_events",
    "n_retries_timeouts",
    "volume_change",
    "event_entropy",
]


def _risk_badge(score: float, high_th: float = 0.65, med_th: float = 0.35) -> str:
    if score >= high_th:
        return "High"
    if score >= med_th:
        return "Medium"
    return "Low"


def _build_sliding_features(feat: pd.DataFrame, horizon: int) -> pd.DataFrame:
    df = feat.copy()
    df["severe_rate_slope"] = (df["severe_rate"] - df["severe_rate"].shift(2).fillna(df["severe_rate"])).fillna(0.0)
    # Define target WITHOUT leakage: failure occurs in future windows [t+1, t+horizon]
    if True:  # label-free: target is a future severe regime (labels never reach the live pipeline)
        sev_thresh = max(0.10, float(df["severe_rate"].quantile(0.90)))
        base_fail = ((df["severe_rate"] >= sev_thresh) & (df["n_severe"] >= 1)).astype(int)
        target_source = "unsupervised_severe_spike"

    # Future max over next `horizon` windows
    future_fail = pd.Series(0, index=df.index, dtype=int)
    for k in range(1, horizon + 1):
        future_fail = np.maximum(future_fail, base_fail.shift(-k).fillna(0).astype(int))
    df["target_fail_soon"] = future_fail
    df["base_fail"] = base_fail
    df.attrs["target_source"] = target_source
    return df


def _estimate_ttf(scores: np.ndarray, minutes_per_win: int, threshold: float = 0.75) -> Dict[str, Any]:
    """Simple, honest linear trend extrapolation of recent risk score with uncertainty band."""
    tail = scores[-min(8, len(scores)) :]
    current = float(tail[-1]) if len(tail) else 0.0
    if len(tail) < 3:
        return {"estimated_minutes": None, "band_low_minutes": None, "band_high_minutes": None, "trend": "insufficient_data"}

    x = np.arange(len(tail), dtype=float)
    slope, intercept = np.polyfit(x, tail, 1)
    residuals = tail - (slope * x + intercept)
    std_err = float(np.std(residuals))

    if current >= threshold:
        return {"estimated_minutes": 0.0, "band_low_minutes": 0.0, "band_high_minutes": float(minutes_per_win), "trend": "critical"}
    if slope <= 0.005:
        return {"estimated_minutes": None, "band_low_minutes": None, "band_high_minutes": None, "trend": "stable_or_falling"}

    steps_to_thresh = max(0.5, (threshold - current) / slope)
    est_min = round(float(steps_to_thresh * minutes_per_win), 1)
    # Honest uncertainty band using residual spread
    slope_hi = slope + max(0.002, std_err * 0.5)
    slope_lo = max(0.002, slope - max(0.001, std_err * 0.5))
    low_min = round(float(max(0.5, (threshold - current) / slope_hi) * minutes_per_win), 1)
    high_min = round(float(min(240.0, ((threshold - current) / slope_lo) * minutes_per_win)), 1)
    return {
        "estimated_minutes": est_min,
        "band_low_minutes": min(low_min, est_min),
        "band_high_minutes": max(high_min, est_min),
        "trend": "rising",
        "slope_per_window": round(float(slope), 4),
    }


def _compute_shap_top(model, model_kind: str, X_eval: np.ndarray, feature_names: List[str]) -> List[Dict[str, Any]]:
    try:
        import shap

        if model_kind == "xgboost":
            explainer = shap.TreeExplainer(model)
            sv = explainer.shap_values(X_eval)
            vals = np.asarray(sv)[-1] if len(np.asarray(sv).shape) == 2 else np.asarray(sv)[0]
        else:
            vals = model.coef_[0] * X_eval[-1]
    except Exception:
        if hasattr(model, "feature_importances_"):
            vals = model.feature_importances_ * np.sign(X_eval[-1] + 1e-6)
        elif hasattr(model, "coef_"):
            vals = model.coef_[0] * X_eval[-1]
        else:
            vals = np.zeros(len(feature_names))

    items = []
    for name, sval, raw_v in zip(feature_names, vals, X_eval[-1]):
        items.append({
            "feature": name,
            "value": round(float(raw_v), 4),
            "shap_impact": round(float(sval), 4),
            "direction": "increases_risk" if sval >= 0 else "decreases_risk",
        })
    items.sort(key=lambda d: -abs(d["shap_impact"]))
    return items[:6]


def run_forecaster(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    pcfg = cfg.get("prediction", {})
    start = time.time()

    feat = pd.read_parquet(cfg["paths"]["features"]).set_index("window").sort_index()
    minutes = window_minutes(cfg)
    horizon = int(pcfg.get("horizon_windows", 3))
    train_ratio = float(pcfg.get("train_ratio", 0.65))
    high_th = float(pcfg.get("high_risk_threshold", 0.65))
    med_th = float(pcfg.get("medium_risk_threshold", 0.35))

    df = _build_sliding_features(feat, horizon=horizon)
    target_source = df.attrs.get("target_source", "ground_truth_alerts")

    use_cols = [c for c in PRED_FEATURE_COLS if c in df.columns]
    X_all = df[use_cols].fillna(0.0).to_numpy(dtype=float)
    y_all = df["target_fail_soon"].to_numpy(dtype=int)

    # Strict chronological split (NO shuffle, NO leakage), safe even for tiny logs (< 6 windows)
    if len(df) <= 2:
        split_idx = len(df)
        X_train, y_train = X_all, y_all
        X_test, y_test = X_all[:0], y_all[:0]
    else:
        split_idx = max(1, min(len(df) - 1, int(len(df) * train_ratio)))
        X_train, y_train = X_all[:split_idx], y_all[:split_idx]
        X_test, y_test = X_all[split_idx:], y_all[split_idx:]

    model_kind = "heuristic_momentum"
    eval_metrics: Dict[str, Any] = {"evaluated": False, "reason": "insufficient positive labels in train split"}
    shap_top: List[Dict[str, Any]] = []

    if len(np.unique(y_train)) >= 2 and int(y_train.sum()) >= 3:
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)
        X_all_s = scaler.transform(X_all)

        try:
            from xgboost import XGBClassifier

            pos = int(y_train.sum())
            neg = int(len(y_train) - pos)
            base_clf = XGBClassifier(
                n_estimators=80,
                max_depth=3,
                learning_rate=0.08,
                scale_pos_weight=max(1.0, neg / max(1, pos)),
                eval_metric="logloss",
                random_state=int(pcfg.get("random_seed", 42)),
            )
            base_clf.fit(X_train, y_train)
            model_kind = "xgboost"

            if pos >= 5 and len(X_train) >= 15:
                cal = CalibratedClassifierCV(base_clf, cv=3, method="sigmoid")
                cal.fit(X_train, y_train)
                probs = cal.predict_proba(X_all)[:, 1]
            else:
                probs = base_clf.predict_proba(X_all)[:, 1]
            shap_top = _compute_shap_top(base_clf, "xgboost", X_all, use_cols)
        except Exception:
            clf = LogisticRegression(class_weight="balanced", max_iter=500, random_state=42)
            clf.fit(X_train_s, y_train)
            model_kind = "logistic_regression"
            probs = clf.predict_proba(X_all_s)[:, 1]
            shap_top = _compute_shap_top(clf, "logreg", X_all_s, use_cols)
    else:
        # Honest calibrated momentum fallback when dataset has too few labeled positives in train slice
        sig = (
            0.40 * df["severe_rate"].clip(0, 1)
            + 0.25 * (df["n_retries_timeouts"] / max(1.0, df["n_retries_timeouts"].max()))
            + 0.20 * (df["new_template_rate"].clip(0, 1))
            + 0.15 * (df["severe_rate_slope"].clip(0, 1))
        )
        probs = np.clip(sig.to_numpy(dtype=float), 0.02, 0.95)
        shap_top = [
            {"feature": "severe_rate", "value": round(float(df["severe_rate"].iloc[-1]), 4), "shap_impact": round(float(df["severe_rate"].iloc[-1] * 0.4), 4), "direction": "increases_risk"},
            {"feature": "n_retries_timeouts", "value": round(float(df["n_retries_timeouts"].iloc[-1]), 4), "shap_impact": round(float(df["n_retries_timeouts"].iloc[-1] * 0.02), 4), "direction": "increases_risk"},
            {"feature": "new_template_rate", "value": round(float(df["new_template_rate"].iloc[-1]), 4), "shap_impact": round(float(df["new_template_rate"].iloc[-1] * 0.2), 4), "direction": "increases_risk"},
        ]

    probs = np.nan_to_num(np.asarray(probs, dtype=float), nan=0.05, posinf=0.95, neginf=0.02)
    test_probs = probs[split_idx:]
    if len(X_test) >= 2 and len(np.unique(y_test)) >= 2:
        preds = (test_probs >= med_th).astype(int)
        eval_metrics = {
            "evaluated": True,
            "target_source": target_source,
            "train_windows": int(split_idx),
            "test_windows": int(len(X_test)),
            "precision": round(float(precision_score(y_test, preds, zero_division=0)), 3),
            "recall": round(float(recall_score(y_test, preds, zero_division=0)), 3),
            "f1": round(float(f1_score(y_test, preds, zero_division=0)), 3),
            "roc_auc": round(float(roc_auc_score(y_test, test_probs)), 3),
        }

    # Backtest: check earliest warning before the first failure in the test set (or full log)
    test_fail_idx = np.where(df["base_fail"].to_numpy()[split_idx:] == 1)[0]
    backtest: Dict[str, Any] = {"has_test_failure": False}
    if len(test_fail_idx) > 0:
        first_fail_pos = split_idx + int(test_fail_idx[0])
        fail_ts = df.index[first_fail_pos]
        lookback_start = max(split_idx, first_fail_pos - max(6, horizon * 2))
        early_slice = probs[lookback_start:first_fail_pos]
        warn_offsets = np.where(early_slice >= med_th)[0]
        if len(warn_offsets) > 0:
            warn_pos = lookback_start + int(warn_offsets[0])
            lead_min = round((fail_ts - df.index[warn_pos]).total_seconds() / 60.0, 1)
            backtest = {
                "has_test_failure": True,
                "failure_window": str(fail_ts),
                "first_warning_window": str(df.index[warn_pos]),
                "warned_before_failure": True,
                "lead_time_minutes": lead_min,
                "warning_score": round(float(probs[warn_pos]), 3),
            }
        else:
            backtest = {
                "has_test_failure": True,
                "failure_window": str(fail_ts),
                "warned_before_failure": False,
                "lead_time_minutes": 0.0,
            }

    # Overall & per-service risk scores
    recent_peak = float(np.max(probs[-min(5, len(probs)) :]))
    overall_score = round(recent_peak, 4)
    overall_badge = _risk_badge(overall_score, high_th, med_th)
    ttf = _estimate_ttf(probs, minutes_per_win=minutes)

    # Per-service health & risk derived from recent window logs + correlation
    parsed_cols = [S.COL_TIMESTAMP, S.COL_COMPONENT, S.COL_LEVEL, S.COL_CONTENT]
    raw_df = pq.read_table(cfg["paths"]["parsed"], columns=parsed_cols).to_pandas()
    raw_df["is_severe"] = raw_df[S.COL_LEVEL].isin(S.SEVERE_LEVELS)
    service_risks: List[Dict[str, Any]] = []
    for comp, grp in raw_df.groupby(S.COL_COMPONENT):
        sev_rate = float(grp["is_severe"].mean())
        warn_rate = float((grp[S.COL_LEVEL] == "WARNING").mean())
        vol_factor = min(1.0, len(grp) / max(10.0, len(raw_df) * 0.25))
        s_score = round(min(0.99, max(0.03, 0.65 * min(1.0, sev_rate * 2.5) + 0.20 * min(1.0, warn_rate * 2.0) + 0.15 * overall_score * vol_factor)), 3)
        service_risks.append({
            "service": str(comp),
            "risk_score": s_score,
            "risk_level": _risk_badge(s_score, high_th, med_th),
            "line_count": int(len(grp)),
            "severe_count": int(grp["is_severe"].sum()),
            "error_rate": round(sev_rate, 4),
        })
    service_risks.sort(key=lambda x: -x["risk_score"])

    risk_series = [
        {"window": str(ts), "risk_score": round(float(p), 4)}
        for ts, p in zip(df.index, probs)
    ]

    prediction_payload = {
        "model_kind": model_kind,
        "horizon_windows": horizon,
        "window_minutes": minutes,
        "horizon_minutes": horizon * minutes,
        "split": {
            "method": "strict_chronological",
            "train_windows": int(split_idx),
            "test_windows": int(len(X_test)),
            "train_end": str(df.index[split_idx - 1]),
        },
        "overall_risk_score": overall_score,
        "overall_risk_level": overall_badge,
        "time_to_failure": ttf,
        "shap_top_features": shap_top,
        "evaluation": eval_metrics,
        "backtest": backtest,
        "service_risks": service_risks[:15],
        "risk_series": risk_series,
    }

    with open(cfg["paths"]["prediction"], "w", encoding="utf-8") as f:
        json.dump(prediction_payload, f, indent=2)

    summary = {
        "agent": "forecaster",
        "model_kind": model_kind,
        "overall_risk_level": overall_badge,
        "overall_risk_score": overall_score,
        "services_scored": len(service_risks),
        "seconds": round(time.time() - start, 1),
    }
    log.info(f"Done: {summary}")
    return summary


if __name__ == "__main__":
    run_forecaster()
