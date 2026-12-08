"""Precursor Analyst (from the linear pipeline's Agent 4): which templates show up shortly BEFORE trouble?

Label-free. The "incidents" are the case's own verified anomaly claims, never ground truth.
For every template seen outside an incident, it tests "an incident starts within HORIZON windows"
against the base rate (lift, one-sided binomial test, Bonferroni over all templates tested); this is
`find_precursors` from logpulse.prediction.forecaster, run only on the visible log.

Guardrail precursor_significance: a template counts only when its corrected p-value is below 0.05 and
it has at least 2 hits. The Forecaster adds significant precursors present in a service's latest
windows to that service's risk; when the set changes, it asks the Forecaster to refresh (re-forecast).
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from logpulse import state as S
from logpulse.cyclic.casefile import ANOMALY, REQ_FORECAST, VERIFIED, CaseFile
from logpulse.cyclic.context import RunContext
from logpulse.prediction.forecaster import find_precursors

AGENT = "precursor"
HORIZON = 3          # windows
MIN_INCIDENTS = 2
MAX_KEEP = 8


def basis(case: CaseFile) -> str:
    """What the last precursor run was based on; the Router re-runs the agent when this changes."""
    ids = sorted(c.id for c in case.by_kind(ANOMALY, {VERIFIED}))
    return f"{case.visible_until}|{','.join(ids)}"


def due(case: CaseFile) -> bool:
    return len(case.by_kind(ANOMALY, {VERIFIED})) >= MIN_INCIDENTS and case.precursor_basis != basis(case)


def analyse(case: CaseFile, ctx: RunContext) -> str:
    case.precursor_basis = basis(case)
    df = ctx.parsed
    minutes = ctx.minutes
    grid = pd.date_range(df[S.COL_TIMESTAMP].min().floor(f"{minutes}min"), df[S.COL_TIMESTAMP].max().floor(f"{minutes}min"),
                         freq=f"{minutes}min")
    incidents = case.by_kind(ANOMALY, {VERIFIED})
    starts = sorted({pd.Timestamp(a.window_start).floor(f"{minutes}min") for a in incidents})
    in_inc = np.zeros(len(grid), dtype=bool)
    for a in incidents:
        s, e = pd.Timestamp(a.window_start), pd.Timestamp(a.window_end)
        in_inc |= (grid >= s.floor(f"{minutes}min")) & (grid < e)
    occ = (df.assign(window=df[S.COL_TIMESTAMP].dt.floor(f"{minutes}min"))
             .groupby(["window", S.COL_EVENT_ID], as_index=False)[S.COL_TIMESTAMP].min()
             .rename(columns={S.COL_TIMESTAMP: "first_ts"}))
    rows = find_precursors(occ, grid, starts, in_inc, HORIZON, minutes)
    names = ctx.template_names()
    sig: List[Dict[str, Any]] = []
    for r in rows:
        ok = bool(r["significant"] and r["support"] >= 2)
        if ok:
            ex = df[df[S.COL_EVENT_ID] == r["event_id"]]
            sig.append({**r, "template": names.get(int(r["event_id"]), "")[:140],
                        "services": list(ex[S.COL_COMPONENT].astype(str).value_counts().index[:3]),
                        "example_line_ids": [int(x) for x in ex[S.COL_LINE_ID].head(3)]})
        if len(sig) >= MAX_KEEP:
            break
    case.guard(AGENT, "precursor_significance", bool(sig),
               f"{len(rows)} template(s) tested against {len(starts)} incident start(s); {len(sig)} significant (Bonferroni p<0.05)")
    before = {p["event_id"] for p in case.precursors}
    case.precursors = sig
    changed = before != {p["event_id"] for p in sig}
    if changed and sig:
        case.post(REQ_FORECAST, AGENT, "forecaster", refresh=True)
    top = ", ".join(f"E{p['event_id']} lift {p['lift']} lead {p['median_lead_minutes']}m" for p in sig[:3])
    return (f"tested {len(rows)} template(s) against {len(starts)} verified incident(s): {len(sig)} significant precursor(s)"
            + (f" [{top}]" if top else "") + ("; asked the Forecaster to refresh" if changed and sig else ""))


def precursor_term(case: CaseFile, ctx: RunContext, service: str, until: pd.Timestamp, lookback: int) -> Dict[str, Any]:
    """Strongest significant precursor seen on `service` in the last `lookback` windows (0 if none)."""
    if not case.precursors:
        return {"precursor": 0.0, "precursor_events": []}
    df = ctx.parsed
    recent = df[(df[S.COL_TIMESTAMP] > until - pd.Timedelta(minutes=ctx.minutes * lookback)) & (df[S.COL_TIMESTAMP] <= until)]
    recent = recent[recent[S.COL_COMPONENT].astype(str) == service]
    present = set(recent[S.COL_EVENT_ID].astype(int))
    hits = [p for p in case.precursors if int(p["event_id"]) in present]
    if not hits:
        return {"precursor": 0.0, "precursor_events": []}
    return {"precursor": round(max(float(p["hit_rate"]) for p in hits), 3), "precursor_events": [int(p["event_id"]) for p in hits]}


def run(case: CaseFile, focus: Dict[str, Any]) -> str:
    return analyse(case, RunContext(case))
