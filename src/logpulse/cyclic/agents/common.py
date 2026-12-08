"""Small helpers shared by the cyclic agents."""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd

from logpulse import state as S
from logpulse.cyclic.casefile import CaseFile, Claim
from logpulse.cyclic.context import RunContext


def scope_mask(df: pd.DataFrame, scope: str) -> pd.Series:
    """Records that belong to a scope: a component name, an entity ("vm:..", "ip:..") or 'system'."""
    if not scope or scope == "system":
        return pd.Series(True, index=df.index)
    if ":" in scope and not scope.startswith("nova"):
        return df[S.COL_ENTITY].astype(str) == scope
    return df[S.COL_COMPONENT].astype(str) == scope


def window_lines(ctx: RunContext, start: str, end: str, scope: str = "", exclude: Optional[List[int]] = None,
                 n: int = 4, bad_only: bool = False) -> List[int]:
    """Best evidence records inside [start, end): error/failure/warning first, then rare templates."""
    tr = ctx.trouble()
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    sub = tr[(tr[S.COL_TIMESTAMP] >= s) & (tr[S.COL_TIMESTAMP] < e)]
    if scope:
        scoped = sub[scope_mask(sub, scope)]
        sub = scoped if not scoped.empty else sub
    if bad_only:
        sub = sub[sub["is_bad"]]
    if exclude:
        sub = sub[~sub[S.COL_LINE_ID].isin(exclude)]
    sub = sub.sort_values(["is_bad", S.COL_TIMESTAMP], ascending=[False, True]).drop_duplicates(S.COL_EVENT_ID)
    return [int(x) for x in sub[S.COL_LINE_ID].head(n)]


def main_service(ctx: RunContext, line_ids: List[int]) -> str:
    rows = ctx.lines(line_ids)
    if rows.empty:
        return "system"
    return str(rows[S.COL_COMPONENT].astype(str).value_counts().index[0])


def bad_rate_profile(ctx: RunContext, service: str, start: pd.Timestamp, end: pd.Timestamp, include_rare: bool = False) -> dict:
    """Bad-record count of a service in [start, end) against its typical rate in same-length spans.

    include_rare also counts records of rare templates (the Detective's notion of "trouble")."""
    df = ctx.parsed
    svc = df[scope_mask(df, service)]
    flag = svc["severe"] | svc["failure"] | svc["warning"]
    if include_rare:
        flag = flag | svc["rare"]
    bad = svc[flag]
    span = max(pd.Timedelta(seconds=30), end - start)
    inside = int(((bad[S.COL_TIMESTAMP] >= start) & (bad[S.COL_TIMESTAMP] < end)).sum())
    t0, t1 = df[S.COL_TIMESTAMP].min(), df[S.COL_TIMESTAMP].max()
    total_spans = max(1.0, (t1 - t0) / span)
    expected = len(bad) / total_spans
    return {"inside": inside, "expected": round(float(expected), 3),
            "ratio": round(float((inside + 0.5) / (expected + 0.5)), 3), "service_bad_total": int(len(bad))}


def scope_rarity(ctx: RunContext, scope: str, score: float) -> dict:
    """Share of visible windows where the same scope already shows a signal at least this strong."""
    sig = ctx.signals
    n = max(1, len(ctx.features))
    if sig.empty:
        return {"windows_as_strong": 0, "share": 0.0}
    same = sig[(sig["scope"] == scope) & (sig["strength"] >= 0.8 * score)]
    k = int(same["window_start"].nunique())
    return {"windows_as_strong": k, "share": round(k / n, 4)}


def periodic_patterns(ctx: RunContext, min_episodes: int = 3, max_cv: float = 0.25) -> dict:
    """(scope, signal) pairs whose episodes recur at a near-constant interval in the visible signal history."""
    sig = ctx.signals
    out = {}
    if sig.empty:
        return out
    gap = pd.Timedelta(minutes=2 * ctx.minutes)
    for (scope, signal), g in sig[sig["scope"] != "system"].groupby(["scope", "signal"]):
        ts = pd.Series(sorted(pd.to_datetime(g["window_start"].unique())))
        starts = ts[ts.diff().fillna(gap * 10) > gap]
        if len(starts) < min_episodes:
            continue
        d = starts.diff().dropna().dt.total_seconds()
        cv = float(d.std() / d.mean()) if d.mean() > 0 else 1.0
        if cv <= max_cv:
            out[(scope, signal)] = {"episodes": int(len(starts)), "period_min": round(float(d.mean()) / 60, 1), "cv": round(cv, 2)}
    return out


def bump(claim: Claim, delta: float, lo: float = 0.05, hi: float = 0.98) -> None:
    claim.confidence = round(float(np.clip(claim.confidence + delta, lo, hi)), 3)


def new_version(case: CaseFile, claim: Claim, by: str, note: str, count: bool = True) -> None:
    """Author revision: bump version, clear the addressed challenges, send it (back) to the Skeptic.

    count=False for rebuilds that were not asked for by a challenge (they do not use the revision cap).
    """
    claim.version += 1
    claim.revisions += int(count)
    claim.history.append({"round": case.round, "event": f"v{claim.version}", "by": by, "note": note[:300]})
    claim.challenges = []
    if claim.status in ("new", "revised"):
        return  # still waiting for the Skeptic: the new version simply replaces the old one
    if claim.status == "verified":
        case.set_status(claim.id, "reopened", by, "revision of a verified claim")
    case.set_status(claim.id, "revised", by, note)
