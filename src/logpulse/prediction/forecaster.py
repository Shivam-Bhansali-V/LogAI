"""Agent 4: Forecaster — precursor templates, a trend band and a High/Medium/Low risk score.

Label-free. The "incidents" it learns from are the Detective's own incidents
(confirmed/downgraded episodes), never ground truth.

Precursors: for every template, the windows where it occurs outside an incident
are tested for "an incident starts within HORIZON windows". Against the base
rate p0 of any such window: lift = hit_rate / p0, a one-sided binomial test
P(X >= hits | n, p0), Bonferroni-corrected over all templates tested, and the
lead time from each occurrence to the next incident start.

Risk score per window (0..1, a score, NOT a probability), noisy-OR of
  anomaly    fused Doctor signal strength in the window
  precursor  hit rate of significant precursors present in the window
  trend      rising anomaly over the last TREND_WINDOWS windows
with a band from the recent spread of the score.
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import binomtest

from logpulse import state as S
from logpulse.config import load_config
from logpulse.detection.doctor import fuse_windows
from logpulse.logger import get_logger
from logpulse.runmeta import window_minutes

log = get_logger("forecaster")

ALPHA = 0.05
MIN_OCCURRENCES = 2
MIN_INCIDENTS = 3  # below this, precursors are reported but enough_history is false
TREND_WINDOWS = 6
W_ANOMALY, W_TREND = 0.8, 0.5
WEAK_PRECURSOR_WEIGHT = 0.5  # unconfirmed precursors (lift >= 2) count half


def _risk_badge(score: float, high_th: float = 0.65, med_th: float = 0.35) -> str:
    if score >= high_th:
        return "High"
    if score >= med_th:
        return "Medium"
    return "Low"


def find_precursors(
    occ: pd.DataFrame, grid: pd.DatetimeIndex, starts: List[pd.Timestamp], in_incident: np.ndarray, horizon: int, minutes: int
) -> List[Dict[str, Any]]:
    """occ: one row per (window, event_id) with first_ts. Returns tested templates, best first."""
    n = len(grid)
    start_pos = sorted({int(grid.searchsorted(s, side="left")) for s in starts})
    soon = np.zeros(n, dtype=bool)  # an incident starts within (w, w + horizon]
    for p in start_pos:
        soon[max(0, p - horizon) : p] = True
    eligible = ~in_incident
    p0 = float(soon[eligible].mean()) if eligible.any() else 0.0
    if p0 <= 0 or p0 >= 1:
        return []

    occ = occ.assign(pos=grid.searchsorted(occ["window"].to_numpy()))
    occ = occ[eligible[occ["pos"].to_numpy()]]
    counts = occ.groupby(S.COL_EVENT_ID)["pos"].size()
    tested = counts[counts >= MIN_OCCURRENCES].index
    starts_arr = np.array(sorted(starts), dtype="datetime64[ns]")
    rows = []
    for eid in tested:
        g = occ[occ[S.COL_EVENT_ID] == eid]
        hit = soon[g["pos"].to_numpy()]
        k, m = int(hit.sum()), int(len(g))
        if k == 0:
            continue
        lift = (k / m) / p0
        p = float(binomtest(k, m, p0, alternative="greater").pvalue)
        ts = g.loc[hit, "first_ts"].to_numpy(dtype="datetime64[ns]")
        nxt = starts_arr[np.minimum(np.searchsorted(starts_arr, ts, side="right"), len(starts_arr) - 1)]
        leads = (nxt - ts) / np.timedelta64(1, "m")
        leads = leads[leads > 0]
        rows.append({
            "event_id": int(eid), "lift": round(float(lift), 3), "support": k, "occurrences": m,
            "hit_rate": round(k / m, 3), "p_value": p,
            "median_lead_minutes": round(float(np.median(leads)), 1) if len(leads) else float(minutes),
            "lead_range_minutes": [round(float(leads.min()), 1), round(float(leads.max()), 1)] if len(leads) else [0.0, float(minutes * horizon)],
        })
    n_tests = max(1, len(tested))
    for r in rows:
        r["p_value"] = round(min(1.0, r["p_value"] * n_tests), 6)  # Bonferroni
        r["significant"] = bool(r["p_value"] < ALPHA and r["lift"] > 1.0)
    rows.sort(key=lambda r: (not r["significant"], r["p_value"], -r["lift"]))
    return rows


def _trend_band(risk: np.ndarray, minutes: int, high_th: float) -> Dict[str, Any]:
    tail = risk[-min(TREND_WINDOWS, len(risk)):]
    if len(tail) < 3:
        return {"estimated_minutes": None, "band_low_minutes": None, "band_high_minutes": None, "trend": "insufficient_data"}
    x = np.arange(len(tail), dtype=float)
    slope, intercept = np.polyfit(x, tail, 1)
    spread = float(np.std(tail - (slope * x + intercept)))
    current = float(tail[-1])
    if current >= high_th:
        return {"estimated_minutes": 0.0, "band_low_minutes": 0.0, "band_high_minutes": float(minutes), "trend": "critical"}
    if slope <= 0.01:
        return {"estimated_minutes": None, "band_low_minutes": None, "band_high_minutes": None, "trend": "stable_or_falling",
                "slope_per_window": round(float(slope), 4)}
    est = (high_th - current) / slope * minutes
    fast = (high_th - current) / (slope + spread + 1e-6) * minutes
    slow = (high_th - current) / max(slope - spread, slope * 0.25) * minutes
    return {"estimated_minutes": round(est, 1), "band_low_minutes": round(min(fast, est), 1),
            "band_high_minutes": round(max(slow, est), 1), "trend": "rising", "slope_per_window": round(float(slope), 4)}


def run_forecaster(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    pcfg = cfg.get("prediction", {})
    start = time.time()
    minutes = window_minutes(cfg)
    horizon = int(pcfg.get("horizon_windows", 3))
    high_th = float(pcfg.get("high_risk_threshold", 0.65))
    med_th = float(pcfg.get("medium_risk_threshold", 0.35))

    feat = pd.read_parquet(cfg["paths"]["features"]).set_index("window").sort_index()
    grid = pd.DatetimeIndex(feat.index)
    n = len(grid)
    with open(cfg["paths"]["templates"], "r", encoding="utf-8") as f:
        names = {e["event_id"]: e["representative"] for e in json.load(f).get("events", [])}
    try:
        with open(cfg["paths"]["correlation"], "r", encoding="utf-8") as f:
            incidents = json.load(f).get("incidents", [])
    except FileNotFoundError:
        incidents = []

    starts = [pd.Timestamp(i["start"]) for i in incidents]
    in_incident = np.zeros(n, dtype=bool)
    for i in incidents:
        in_incident |= (grid >= pd.Timestamp(i["start"])) & (grid < pd.Timestamp(i["end"]))

    df = pq.read_table(cfg["paths"]["parsed"], columns=[S.COL_LINE_ID, S.COL_TIMESTAMP, S.COL_EVENT_ID]).to_pandas()
    df["window"] = df[S.COL_TIMESTAMP].dt.floor(f"{minutes}min")
    occ = df.groupby(["window", S.COL_EVENT_ID], as_index=False).agg(first_ts=(S.COL_TIMESTAMP, "min"), line_id=(S.COL_LINE_ID, "min"))
    del df

    tested = find_precursors(occ, grid, starts, in_incident, horizon, minutes) if starts else []
    enough = len(starts) >= MIN_INCIDENTS
    for r in tested:
        r["template"] = names.get(r["event_id"], "")
    precursors = [r for r in tested if r["significant"] or (r["lift"] >= 2.0 and r["support"] >= 2)][:25]

    # ---- risk score per window
    sig = pd.read_parquet(cfg["paths"]["signals"]) if cfg["paths"]["signals"].exists() else pd.DataFrame()
    anomaly = fuse_windows(sig)["fused"].reindex(grid, fill_value=0.0).to_numpy() if not sig.empty else np.zeros(n)

    weight = {r["event_id"]: r["hit_rate"] * (1.0 if r["significant"] else WEAK_PRECURSOR_WEIGHT) for r in precursors}
    prec = np.zeros(n)
    prec_line: Dict[int, List[int]] = {}
    if weight:
        hits = occ[occ[S.COL_EVENT_ID].isin(weight.keys())].assign(pos=lambda d: grid.searchsorted(d["window"].to_numpy()))
        for pos, g in hits.groupby("pos"):
            w = np.array([weight[e] for e in g[S.COL_EVENT_ID]])
            prec[int(pos)] = 1.0 - float(np.prod(1.0 - np.clip(w, 0, 0.95)))
            prec_line[int(pos)] = [int(x) for x in g["line_id"]]

    smooth = pd.Series(anomaly).ewm(span=3).mean().to_numpy()
    rising = np.clip(pd.Series(smooth).diff(TREND_WINDOWS // 2).fillna(0).to_numpy() * 2, 0, 1)
    risk = 1.0 - (1.0 - W_ANOMALY * anomaly) * (1.0 - prec) * (1.0 - W_TREND * rising)
    spread = pd.Series(risk).rolling(TREND_WINDOWS, min_periods=2).std().fillna(0).to_numpy()
    risk_series = [
        {"window": str(ts), "risk_score": round(float(r), 4), "band_low": round(float(max(0, r - 1.5 * s)), 4),
         "band_high": round(float(min(1, r + 1.5 * s)), 4), "anomaly": round(float(a), 4), "precursor": round(float(p), 4)}
        for ts, r, s, a, p in zip(grid, risk, spread, anomaly, prec)
    ]

    recent = slice(max(0, n - 3), n)
    last = max(range(recent.start, n), key=lambda i: risk[i]) if n else 0
    overall = round(float(risk[recent].max()), 4) if n else 0.0
    level = _risk_badge(overall, high_th, med_th)

    present = [r for r in precursors if r["event_id"] in {e for i in range(recent.start, n) for e in occ.loc[(occ["window"] == grid[i]), S.COL_EVENT_ID]}]
    if present and present[0]["significant"]:
        lo = min(r["lead_range_minutes"][0] for r in present if r["significant"])
        hi = max(r["lead_range_minutes"][1] for r in present if r["significant"])
        ttf = {"estimated_minutes": present[0]["median_lead_minutes"], "band_low_minutes": lo, "band_high_minutes": hi,
               "trend": "precursor", "basis": f"precursor E{present[0]['event_id']} seen in the last windows"}
    else:
        ttf = _trend_band(risk, minutes, high_th)

    drivers = [
        {"feature": "anomaly_signal", "value": round(float(anomaly[last]), 4), "impact": round(float(W_ANOMALY * anomaly[last]), 4),
         "why": "fused strength of the Doctor's label-free signals in the latest windows"},
        {"feature": "precursor_templates", "value": round(float(prec[last]), 4), "impact": round(float(prec[last]), 4),
         "why": (f"{len(present)} precursor template(s) present: " + ", ".join(f"E{r['event_id']} (lift {r['lift']:.1f})" for r in present[:3]))
         if present else "no precursor template in the latest windows", "line_ids": prec_line.get(last, [])[:5]},
        {"feature": "rising_trend", "value": round(float(rising[last]), 4), "impact": round(float(W_TREND * rising[last]), 4),
         "why": f"anomaly score trend over the last {TREND_WINDOWS} windows"},
    ]
    drivers.sort(key=lambda d: -d["impact"])
    for d in drivers:  # field names the Next.js console reads
        d["shap_impact"] = d["impact"]
        d["direction"] = "increases_risk"

    # self-check on the last detected incident: did the score warn before it started?
    backtest: Dict[str, Any] = {"has_test_failure": False, "note": "checked against the Detective's own incidents, not labels"}
    if starts:
        p = int(grid.searchsorted(max(starts)))
        lo = max(0, p - horizon)
        warn = [i for i in range(lo, p) if risk[i] >= med_th]
        backtest.update({"has_test_failure": True, "failure_window": str(grid[min(p, n - 1)]),
                         "warned_before_failure": bool(warn),
                         "first_warning_window": str(grid[warn[0]]) if warn else None,
                         "lead_time_minutes": float((p - warn[0]) * minutes) if warn else 0.0})

    # ---- per-service risk (recent windows weigh more)
    pcols = [S.COL_TIMESTAMP, S.COL_COMPONENT, S.COL_LEVEL]
    raw = pq.read_table(cfg["paths"]["parsed"], columns=pcols).to_pandas()
    raw["is_severe"] = raw[S.COL_LEVEL].isin(S.SEVERE_LEVELS)
    service_risks: List[Dict[str, Any]] = []
    total = max(1, len(raw))
    for comp, grp in raw.groupby(S.COL_COMPONENT):
        sev_rate = float(grp["is_severe"].mean())
        vol = min(1.0, len(grp) / max(10.0, total * 0.25))
        s_score = round(min(0.99, 0.7 * min(1.0, sev_rate * 2.5) + 0.3 * overall * vol), 3)
        service_risks.append({"service": str(comp), "risk_score": s_score, "risk_level": _risk_badge(s_score, high_th, med_th),
                              "line_count": int(len(grp)), "severe_count": int(grp["is_severe"].sum()), "error_rate": round(sev_rate, 4)})
    del raw
    service_risks.sort(key=lambda x: -x["risk_score"])

    precursors_doc = {
        "incidents_used": len(starts),
        "enough_history": enough,
        "horizon_windows": horizon,
        "horizon_minutes": horizon * minutes,
        "templates_tested": len(tested),
        "precursors": precursors,
        "note": ("Precursors are templates that occur more often than chance in the "
                 f"{horizon * minutes} min before an incident detected in this same log; p-values are "
                 "Bonferroni-corrected." + ("" if enough else f" Only {len(starts)} incident(s): treat as indicative, not proven.")),
    }
    prediction_payload = {
        "model_kind": "risk_score",
        "overall_risk_score": overall,
        "overall_risk_level": level,
        "horizon_windows": horizon,
        "window_minutes": minutes,
        "horizon_minutes": horizon * minutes,
        "time_to_failure": ttf,
        "drivers": drivers,
        "shap_top_features": drivers,
        "risk_series": risk_series,
        "backtest": backtest,
        "service_risks": service_risks[:15],
        "note": "Risk score combines current anomaly strength, learned precursor templates and trend. It is a score, not a probability.",
    }
    with open(cfg["paths"]["precursors"], "w", encoding="utf-8") as f:
        json.dump(precursors_doc, f, indent=2)
    with open(cfg["paths"]["prediction"], "w", encoding="utf-8") as f:
        json.dump(prediction_payload, f, indent=2)

    summary = {
        "agent": "forecaster",
        "model_kind": "risk_score",
        "overall_risk_level": level,
        "overall_risk_score": overall,
        "precursors": len(precursors),
        "significant_precursors": sum(r["significant"] for r in precursors),
        "incidents_used": len(starts),
        "services_scored": len(service_risks),
        "seconds": round(time.time() - start, 1),
    }
    log.info(f"Done: {summary}")
    return summary


if __name__ == "__main__":
    run_forecaster()
