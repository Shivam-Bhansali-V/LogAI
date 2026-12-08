"""Forecaster: per-service risk forecasts, falsification tests, scoring against reality, recalibration.

A forecast claim says "service S shows trouble within the next H minutes" with
probability p (its confidence). When the Reality step reveals new log windows,
past forecasts are scored (Brier) and overconfidence triggers recalibration
(back edge 8). Hypotheses' testable predictions are checked here (back edge 3),
and disputes with the Sentinel are rerun with a different horizon (back edge 4).
"""

from __future__ import annotations

import json
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from logpulse import state as S
from logpulse.cyclic.agents.common import bad_rate_profile, bump, new_version, scope_mask, window_lines
from logpulse.cyclic.casefile import (
    ANOMALY, APPEALED, CHALLENGED, FORECAST, HYPOTHESIS, REJECTED, REJECTED_FINAL, REOPENED, REQ_FORECAST,
    REQ_RECALIBRATE, REQ_SCORE, REQ_TEST_PREDICTION, SUPERSEDED, TERMINAL, VERIFIED, Appeal, CaseFile, Claim, Dispute,
    short_id,
)
from logpulse.cyclic.agents.precursor import precursor_term
from logpulse.cyclic.context import RunContext

AGENT = "forecaster"
LOOKBACK_WINDOWS = 5
HORIZON_WINDOWS = 3
TOP_SERVICES = 3


def _level(risk: float) -> str:
    return "High" if risk >= 0.65 else "Medium" if risk >= 0.35 else "Low"


def _risk(ctx: RunContext, service: str, until: pd.Timestamp, lookback: int, case: CaseFile | None = None) -> Dict[str, Any]:
    span = pd.Timedelta(minutes=ctx.minutes * lookback)
    start = until - span
    prof = bad_rate_profile(ctx, service, start, until + pd.Timedelta(seconds=1))
    sig = ctx.signals
    anom = 0.0
    if not sig.empty:
        rec = sig[(sig["window_start"] > start) & (sig["window_start"] <= until)]
        comps = set()
        for _, r in rec.iterrows():
            ids = json.loads(r["detail"]).get("line_ids", [])[:5]
            if ids and service in set(ctx.lines(ids)[S.COL_COMPONENT].astype(str)):
                anom = max(anom, float(r["strength"]))
                comps.add(r["signal"])
    df = ctx.parsed
    bad = df[scope_mask(df, service) & (df["severe"] | df["failure"] | df["warning"])]
    mid = start + span / 2
    first = int(((bad[S.COL_TIMESTAMP] > start) & (bad[S.COL_TIMESTAMP] <= mid)).sum())
    second = int(((bad[S.COL_TIMESTAMP] > mid) & (bad[S.COL_TIMESTAMP] <= until)).sum())
    trend = float(np.clip((second - first) / max(1, first + second), 0, 1))
    rate_term = float(np.clip((prof["ratio"] - 1.0) / 4.0, 0, 1))
    pre = precursor_term(case, ctx, service, until, 2) if case is not None else {"precursor": 0.0, "precursor_events": []}
    risk = 1.0 - (1.0 - 0.6 * anom) * (1.0 - 0.5 * rate_term) * (1.0 - 0.3 * trend) * (1.0 - 0.4 * pre["precursor"])
    return {"risk_score": round(float(risk), 4), "anomaly_strength": round(anom, 3), "bad_recent": prof["inside"],
            "bad_expected": prof["expected"], "rate_ratio": prof["ratio"], "trend": round(trend, 3), **pre}


def _services(ctx: RunContext, until: pd.Timestamp, case: CaseFile) -> List[str]:
    span = pd.Timedelta(minutes=ctx.minutes * LOOKBACK_WINDOWS)
    tr = ctx.trouble()
    rec = tr[(tr[S.COL_TIMESTAMP] > until - span) & tr["is_bad"]]
    svcs = list(rec[S.COL_COMPONENT].astype(str).value_counts().index[:6])
    for a in case.by_kind(ANOMALY):
        if a.status in TERMINAL - {VERIFIED}:
            continue
        if pd.Timestamp(a.window_end) >= until - span:
            svcs.append(a.data.get("service", a.scope))
    return list(dict.fromkeys(s for s in svcs if s and s != "system"))


def forecast(case: CaseFile, ctx: RunContext, horizon: int = HORIZON_WINDOWS, refresh: bool = False) -> str:
    until = pd.Timestamp(case.visible_until) if case.visible_until else ctx.parsed[S.COL_TIMESTAMP].max()
    issued = str(until)
    active = {(c.scope, c.data.get("issued_at")) for c in case.by_kind(FORECAST) if c.status not in TERMINAL - {VERIFIED}}
    scored = []
    for svc in _services(ctx, until, case):
        r = _risk(ctx, svc, until, LOOKBACK_WINDOWS, case)
        scored.append((svc, r))
    scored.sort(key=lambda x: -x[1]["risk_score"])
    anomaly_svcs = {a.data.get("service", a.scope) for a in case.by_kind(ANOMALY)}
    chosen = scored[:TOP_SERVICES] + [x for x in scored[TOP_SERVICES:] if x[0] in anomaly_svcs]
    made = []
    for svc, r in chosen:
        p = float(np.clip(r["risk_score"] * case.forecaster_calibration, 0.05, 0.95))
        if (svc, issued) in active:
            old = next((c for c in case.by_kind(FORECAST) if c.scope == svc and c.data.get("issued_at") == issued
                        and c.status not in TERMINAL - {VERIFIED}), None)
            if not refresh or old is None or abs(old.confidence - p) < 0.05:
                continue
            case.set_status(old.id, SUPERSEDED, AGENT, f"refreshed with precursors: p {old.confidence} -> {round(p, 3)}")
        H = horizon * ctx.minutes
        c = Claim(
            id=short_id("F"), kind=FORECAST, author=AGENT, scope=svc, window_start=issued,
            window_end=str(until + pd.Timedelta(minutes=H)), confidence=round(p, 3),
            statement=f"{svc} risk {_level(r['risk_score'])} (score {r['risk_score']}) for the next {H} min",
            evidence_line_ids=window_lines(ctx, str(until - pd.Timedelta(minutes=ctx.minutes * LOOKBACK_WINDOWS)),
                                           str(until + pd.Timedelta(seconds=1)), svc, n=4, bad_only=True),
            data={**r, "level": _level(r["risk_score"]), "horizon_minutes": H, "issued_at": issued,
                  "calibration": case.forecaster_calibration},
            params={"lookback_windows": LOOKBACK_WINDOWS, "horizon_windows": horizon},
        )
        case.add_claim(c)
        made.append(c)
    disputes = detect_disputes(case, ctx)
    return f"{len(made)} forecast(s) at {issued}: " + ", ".join(f"{c.scope}={c.data['level']}" for c in made) + \
        (f"; opened {disputes} dispute(s)" if disputes else "")


def detect_disputes(case: CaseFile, ctx: RunContext) -> int:
    """Sentinel and Forecaster disagree on the same service and time -> DISPUTE item (back edge 4)."""
    n = 0
    known = {(d.anomaly_claim, d.forecast_claim) for d in case.disputes}
    for f in case.by_kind(FORECAST):
        if f.status in TERMINAL - {VERIFIED}:
            continue
        issued = pd.Timestamp(f.data["issued_at"])
        lookback = issued - pd.Timedelta(minutes=ctx.minutes * LOOKBACK_WINDOWS)
        for a in case.by_kind(ANOMALY):
            if a.data.get("service", a.scope) != f.scope or pd.Timestamp(a.window_end) < lookback:
                continue
            live = a.status not in (REJECTED, REJECTED_FINAL, SUPERSEDED)
            disagree = (live and a.confidence >= 0.5 and f.data["level"] == "Low") or (not live and f.data["level"] == "High")
            if disagree and (a.id, f.id) not in known:
                case.disputes.append(Dispute(id=short_id("D"), anomaly_claim=a.id, forecast_claim=f.id, scope=f.scope,
                                             window=a.window_start, notes=[f"Sentinel says {'anomalous' if live else 'normal'} "
                                             f"(score {a.confidence:.2f}); Forecaster says risk {f.data['level']}"]))
                n += 1
    return n


def test_prediction(case: CaseFile, ctx: RunContext, h: Claim) -> str:
    p = h.data.get("prediction") or {}
    if not p:
        return f"{h.id}: no testable prediction"
    onset = pd.Timestamp(p["cause_onset"])
    within = pd.Timedelta(minutes=int(p["within_minutes"]))
    prof = bad_rate_profile(ctx, p["effect"], onset, onset + within, include_rare=True)
    df = ctx.parsed
    eff = df[scope_mask(df, p["effect"]) & (df["severe"] | df["failure"] | df["warning"] | df["rare"]) & (df[S.COL_TIMESTAMP] > onset)
             & (df[S.COL_TIMESTAMP] <= onset + within)]
    confirmed = prof["inside"] >= 2 and prof["ratio"] >= 1.5
    first = str(eff[S.COL_TIMESTAMP].min()) if not eff.empty else ""
    h.data["prediction_test"] = {
        "claim": f"if {p['cause']} is the root cause, {p['effect']} degrades within {p['within_minutes']} min",
        "observed_bad": prof["inside"], "expected_bad": prof["expected"], "ratio": prof["ratio"],
        "first_effect_at": first, "effect_line_ids": [int(x) for x in eff[S.COL_LINE_ID].head(3)],
        "result": "confirmed" if confirmed else "failed",
    }
    if confirmed:
        bump(h, +0.1)
        h.evidence_line_ids = list(dict.fromkeys(h.evidence_line_ids + h.data["prediction_test"]["effect_line_ids"]))[:12]
    else:
        bump(h, -0.15)
    return f"tested {h.id}: {h.data['prediction_test']['claim']} -> {h.data['prediction_test']['result']} " \
           f"({prof['inside']} bad vs {prof['expected']} expected)"


def score(case: CaseFile, ctx: RunContext) -> str:
    until = pd.Timestamp(case.visible_until) if case.visible_until else ctx.parsed[S.COL_TIMESTAMP].max()
    rows = []
    for f in case.by_kind(FORECAST):
        if f.status in (SUPERSEDED, REJECTED_FINAL) or f.data.get("scored"):
            continue
        issued = pd.Timestamp(f.data["issued_at"])
        end = issued + pd.Timedelta(minutes=f.data["horizon_minutes"])
        if end > until:
            continue
        prof = bad_rate_profile(ctx, f.scope, issued, end)
        outcome = int(prof["inside"] >= 1 and prof["ratio"] >= 1.5)
        brier = round((f.confidence - outcome) ** 2, 4)
        f.data.update({"scored": True, "outcome": outcome, "brier": brier, "observed_bad": prof["inside"]})
        row = {"forecast": f.id, "service": f.scope, "p": f.confidence, "level": f.data["level"], "outcome": outcome,
               "brier": brier, "observed_bad": prof["inside"], "expected_bad": prof["expected"],
               "overconfident": f.confidence >= 0.6 and outcome == 0, "underconfident": f.confidence <= 0.3 and outcome == 1}
        rows.append(row)
        case.set_status(f.id, SUPERSEDED, AGENT, f"scored against reality: outcome {outcome}, Brier {brier}")
    case.forecast_scores.extend(rows)
    over = [r for r in rows if r["overconfident"]]
    if over:
        case.post(REQ_RECALIBRATE, AGENT, "forecaster", gap=float(np.mean([r["p"] - r["outcome"] for r in over])), n=len(over))
    mean_brier = round(float(np.mean([r["brier"] for r in rows])), 4) if rows else None
    return f"scored {len(rows)} past forecast(s), mean Brier {mean_brier}, {len(over)} overconfident"


def recalibrate(case: CaseFile, gap: float) -> str:
    old = case.forecaster_calibration
    case.forecaster_calibration = round(max(0.4, old * (1 - 0.5 * gap)), 3)
    factor = case.forecaster_calibration / old
    for f in case.by_kind(FORECAST):
        if f.status not in TERMINAL:
            f.confidence = round(max(0.05, f.confidence * factor), 3)
    return f"recalibrated: shrink {old} -> {case.forecaster_calibration}"


def _revise(case: CaseFile, ctx: RunContext, f: Claim) -> str:
    text = " ".join(f.challenges).lower()
    fixes = []
    if "evidence" in text:
        until = pd.Timestamp(f.data["issued_at"])
        f.evidence_line_ids = window_lines(ctx, str(until - pd.Timedelta(minutes=ctx.minutes * 2 * LOOKBACK_WINDOWS)),
                                           str(until + pd.Timedelta(seconds=1)), f.scope, n=4)
        fixes.append(f"re-cited {len(f.evidence_line_ids)} records over a longer lookback")
    if "confidence" in text or "no trouble" in text or not fixes:
        f.confidence = round(max(0.05, min(f.confidence, float(f.data.get("risk_score", 0.3)) * case.forecaster_calibration) * 0.85), 3)
        if "no trouble" in text and f.data.get("level") == "High":
            f.data["level"] = "Medium"
        fixes.append(f"confidence set to {f.confidence}")
    new_version(case, f, AGENT, "; ".join(fixes))
    return f"revised {f.id}: " + "; ".join(fixes)


def dispute_rerun(case: CaseFile, ctx: RunContext, d) -> str:
    f, a = case.claims[d.forecast_claim], case.claims[d.anomaly_claim]
    until = pd.Timestamp(f.data["issued_at"])
    r = _risk(ctx, f.scope, until, LOOKBACK_WINDOWS * 2)
    lvl = _level(r["risk_score"])
    holds = a.data.get("dispute_rerun", {}).get("holds", True)
    agree = (holds and lvl != "Low") or (not holds and lvl == "Low")
    d.notes.append(f"Forecaster rerun with a {LOOKBACK_WINDOWS * 2}-window lookback: risk {r['risk_score']} ({lvl}); "
                   f"{'now agrees' if agree else 'still disagrees'}")
    if agree:
        if holds:
            f.data.update({**r, "level": lvl})
            f.confidence = round(float(np.clip(r["risk_score"] * case.forecaster_calibration, 0.05, 0.95)), 3)
            f.statement = f"{f.scope} risk {lvl} (score {r['risk_score']}) for the next {f.data['horizon_minutes']} min"
            new_version(case, f, AGENT, "dispute rerun: longer lookback agrees with the Sentinel")
            d.outcome = f"forecast {f.id} revised to {lvl}"
        else:
            bump(a, -0.2)
            new_version(case, a, AGENT, "dispute rerun: both reruns say normal")
            d.outcome = f"anomaly {a.id} weakened"
        d.stage = "resolved"
    else:
        d.stage = "arbitrate"
    return d.notes[-1]


def _appeal_check(case: CaseFile, ctx: RunContext, f: Claim) -> str:
    f.appeal_considered = True
    case.set_status(f.id, REJECTED_FINAL, AGENT, "forecasts are re-issued on new data instead of appealed")
    return f"{f.id}: rejection accepted"


def run(case: CaseFile, focus: Dict[str, Any]) -> str:
    ctx = RunContext(case)
    if focus["type"] == "dispute":
        return dispute_rerun(case, ctx, next(d for d in case.disputes if d.id == focus["dispute_id"]))
    if focus["type"] == "request":
        req = next(r for r in case.requests if r.id == focus["request_id"])
        req.status = "done"
        if req.kind == REQ_FORECAST:
            req.result = forecast(case, ctx, refresh=bool(req.payload.get("refresh")))
        elif req.kind == REQ_TEST_PREDICTION:
            h = case.claims.get(req.claim_id)
            req.result = test_prediction(case, ctx, h) if h and h.kind == HYPOTHESIS else "no hypothesis"
        elif req.kind == REQ_SCORE:
            req.result = score(case, ctx)
        elif req.kind == REQ_RECALIBRATE:
            req.result = recalibrate(case, float(req.payload.get("gap", 0.3)))
        else:
            req.result = f"skipped {req.kind}"
        return req.result
    out = []
    for cid in focus["ids"]:
        f = case.claims[cid]
        if f.status in (CHALLENGED, REOPENED):
            out.append(_revise(case, ctx, f))
        elif f.status == REJECTED:
            out.append(_appeal_check(case, ctx, f))
    return " | ".join(out)
