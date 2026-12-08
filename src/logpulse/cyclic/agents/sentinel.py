"""Sentinel: detects anomalies, rescans on request, reruns with another baseline in disputes.

Includes the Pathologist stage: before a claim leaves the Sentinel its score must
pass the evidence threshold and the detector agreement check. The Sentinel
self-corrects first (revisits the window for more evidence) and only then
caps the score it could not support.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from logpulse import state as S
from logpulse.cyclic import guardrails as G
from logpulse.cyclic.agents.common import (
    bad_rate_profile, bump, main_service, new_version, periodic_patterns, scope_mask, scope_rarity, window_lines,
)
from logpulse.cyclic.casefile import (
    ANOMALY, APPEALED, CHALLENGED, REJECTED, REJECTED_FINAL, REOPENED, REQ_FORECAST, REQ_REBUILD, REQ_RESCAN, REQ_SCAN,
    Appeal, CaseFile, Claim, short_id,
)
from logpulse.cyclic.context import RunContext
import json

from logpulse.detection.doctor import MIN_STRENGTH, TYPE_OF_SIGNAL, _episodes, _finding, fuse_windows
from logpulse.detection.signals import EXTREME

MAX_NEW_CLAIMS = 8
AGENT = "sentinel"


# ---------------------------------------------------------------- detection
def _candidate_findings(ctx: RunContext, since: pd.Timestamp | None):
    sig = ctx.signals
    if sig.empty:
        return []
    fused = fuse_windows(sig)
    flagged = fused.index[fused["max_strength"] >= MIN_STRENGTH].tolist()
    step = pd.Timedelta(minutes=ctx.minutes)
    # One episode per abnormal ENTITY (vm:, ip:, block:, ...), built from that entity's own windows,
    # dated back to when its slow operation began. Pooling entities fused a VM's 2-minute slow
    # spawn with other VMs and with an unrelated periodic API blip into one 8-minute claim.
    # Windows that only carry system-wide signals form claims of their own, judged on their own.
    strong = sig[sig["strength"] >= MIN_STRENGTH]
    ent = strong[strong["scope"].astype(str).str.contains(":")]
    per_entity: Dict[str, set] = {}
    covered: set = set()
    for scope, ws, detail in zip(ent["scope"], ent["window_start"], ent["detail"]):
        per_entity.setdefault(scope, set()).add(ws)
        covered.add(ws)
        began = json.loads(detail).get("span_start")
        if began:  # the windows the slow operation was already running in belong to this entity too
            w = pd.Timestamp(began).floor(f"{ctx.minutes}min")
            while w < ws:
                covered.add(w)
                w += step
    out = []
    for scope, wins in per_entity.items():
        for windows in _episodes(sorted(wins), ctx.minutes):
            if since is not None and windows[-1] <= since:
                continue
            rows = sig[sig["window_start"].isin(windows) & (sig["strength"] >= MIN_STRENGTH * 0.5)
                       & sig["scope"].isin([scope, "system"])]
            f = _finding(rows, fused, windows, ctx.minutes)
            f.scope = scope
            _date_back(f, rows, ctx.minutes)
            out.append(f)
    for windows in _episodes([w for w in flagged if w not in covered], ctx.minutes):
        if since is not None and windows[-1] <= since:
            continue
        rows = sig[sig["window_start"].isin(windows) & (sig["strength"] >= MIN_STRENGTH * 0.5)]
        out.append(_finding(rows, fused, windows, ctx.minutes))
    out.sort(key=lambda f: -f.score)
    return out


def _date_back(f, rows: pd.DataFrame, minutes: int) -> None:
    """A slow operation ('took 42 s', logged at 21:08:10) was already running at 21:07:28: start the
    episode at the window where the slowest operation on the claim's own scope began."""
    starts = []
    for scope, detail in zip(rows["scope"], rows["detail"]):
        if scope == f.scope:
            s = json.loads(detail).get("span_start")
            if s:
                starts.append(pd.Timestamp(s))
    if starts:
        first = min(starts).floor(f"{minutes}min")
        if first < pd.Timestamp(f.window_start):
            f.window_start = str(first)


def _pathologist(case: CaseFile, claim: Claim, ctx: RunContext) -> None:
    """Self-correcting guardrail loop: check -> revisit evidence -> re-check; cap what stays unsupported."""
    iters: List[Dict[str, Any]] = []
    for i in range(case.budget.max_self_corrections + 1):
        ev_ok = G.evidence_threshold(case, claim, ctx)
        ag_ok = G.detector_agreement(case, claim, EXTREME)
        iters.append({"iteration": i + 1, "evidence_ok": ev_ok, "agreement_ok": ag_ok, "evidence": len(claim.evidence_line_ids)})
        if ev_ok and ag_ok:
            break
        if not ev_ok and i < case.budget.max_self_corrections:
            extra = window_lines(ctx, claim.window_start, claim.window_end, claim.scope, exclude=claim.evidence_line_ids, n=4)
            if not extra:
                extra = window_lines(ctx, claim.window_start, claim.window_end, "", exclude=claim.evidence_line_ids, n=4)
            claim.evidence_line_ids = list(dict.fromkeys(claim.evidence_line_ids + extra))
            continue
        break
    if not (iters[-1]["evidence_ok"] and iters[-1]["agreement_ok"]):
        cap = 0.45
        if claim.confidence > cap:
            claim.data["uncapped_score"] = claim.confidence
            claim.confidence = cap
        claim.data["pathologist_flag"] = "score capped: " + ", ".join(
            k for k, v in (("evidence", iters[-1]["evidence_ok"]), ("agreement", iters[-1]["agreement_ok"])) if not v)
    case.self_corrections.append({"agent": "pathologist", "claim": claim.id, "round": case.round,
                                  "iterations": len(iters), "corrected": len(iters) > 1, "trace": iters})


def scan(case: CaseFile, ctx: RunContext, since: pd.Timestamp | None, note: str = "") -> List[str]:
    # the same scope in an overlapping window is the same episode, and a system-wide candidate
    # adds nothing to a window already claimed; but two VMs failing in the same minute are two claims
    existing = [(pd.Timestamp(c.window_start), pd.Timestamp(c.window_end), c.scope) for c in case.by_kind(ANOMALY)]
    made: List[str] = []
    for f in _candidate_findings(ctx, since):
        ws, we = pd.Timestamp(f.window_start), pd.Timestamp(f.window_end)
        if any(ws < e and s < we and (sc == f.scope or ":" not in str(f.scope)) for s, e, sc in existing):
            continue
        if len(made) >= MAX_NEW_CLAIMS:
            case.ingest.setdefault("below_cut_candidates", 0)
            case.ingest["below_cut_candidates"] += 1
            continue
        service = main_service(ctx, f.evidence_line_ids)
        claim = Claim(
            id=short_id("A"), kind=ANOMALY, author=AGENT, scope=f.scope, window_start=f.window_start, window_end=f.window_end,
            confidence=round(float(f.score), 3), evidence_line_ids=list(f.evidence_line_ids),
            statement=f"{f.type or 'anomaly'} on {f.scope} between {f.window_start} and {f.window_end} (peak {f.peak_window}, score {f.score:.2f})",
            data={"score": float(f.score), "signals": f.signals, "reasons": f.reasons, "peak_window": f.peak_window,
                  "type": f.type, "detectors": f.detectors, "service": service,
                  "signal_line_ids": list(f.evidence_line_ids),
                  "other_rows": int(len(_rows_in(ctx, f.window_start, f.window_end)) > len(f.signals))},
            params={"baseline": "past-only robust z (signals)", "min_strength": MIN_STRENGTH, "visible_until": case.visible_until},
        )
        _pathologist(case, claim, ctx)
        case.add_claim(claim)
        made.append(claim.id)
    return made


def _rows_in(ctx: RunContext, start: str, end: str) -> pd.DataFrame:
    sig = ctx.signals
    if sig.empty:
        return sig
    return sig[(sig["window_start"] >= pd.Timestamp(start)) & (sig["window_start"] < pd.Timestamp(end))
               & (sig["strength"] >= MIN_STRENGTH * 0.5)]


def _strip_routine(case: CaseFile, ctx: RunContext, c: Claim) -> str:
    """Skeptic found the claim's main signal is a routine schedule: drop that component, re-scope to what is left."""
    routine_sig = {"error_spike": "error_rate", "rare_template_burst": "rare_template", "param_outlier": "param_outlier",
                   "template_mix": "template_mix", "volume_shift": "volume"}.get(c.data.get("type"), "")
    rows = _rows_in(ctx, c.window_start, c.window_end)
    routine = set(periodic_patterns(ctx)) | {(c.scope, routine_sig)}
    rows = rows[[(sc, sg) not in routine for sc, sg in zip(rows["scope"], rows["signal"])]]
    if rows.empty:
        return ""
    ranked = rows.sort_values("strength", ascending=False)
    top = ranked.drop_duplicates("signal")
    signals = [{"signal": r["signal"], "strength": round(float(r["strength"]), 3), "why": json.loads(r["detail"]).get("why", "")}
               for _, r in top.iterrows()]
    weights: Dict[str, float] = {}
    for sc, st in zip(rows["scope"], rows["strength"]):
        if sc and sc != "system":
            weights[sc] = weights.get(sc, 0.0) + float(st)
    ids: List[int] = []
    for d in ranked["detail"]:
        ids += [int(i) for i in json.loads(d).get("line_ids", []) if int(i) not in ids]
    old = f"{c.data.get('type')} on {c.scope}"
    c.scope = max(weights, key=weights.get) if weights else "system"
    score = 1.0 - float(np.prod([1.0 - s["strength"] for s in signals]))
    c.data.update({"signals": signals, "score": round(score, 4), "type": TYPE_OF_SIGNAL.get(signals[0]["signal"], "anomaly"),
                   "detectors": sorted({s["signal"] for s in signals}), "removed_routine": old, "other_rows": 0,
                   "reasons": [f"{s['signal']}: {s['why']}" for s in signals], "signal_line_ids": ids[:8]})
    c.evidence_line_ids = ids[:8]
    c.data["service"] = main_service(ctx, c.evidence_line_ids)
    c.confidence = round(score, 3)
    c.statement = f"{c.data['type']} on {c.scope} between {c.window_start} and {c.window_end} (score {score:.2f}; routine {old} removed)"
    return f"removed routine component ({old}); re-scoped to {c.scope}"


# ---------------------------------------------------------------- revisions (back edge 1)
def _revise(case: CaseFile, ctx: RunContext, c: Claim) -> str:
    fixes = []
    text = " ".join(c.challenges).lower()
    if "periodicity" in text:
        fix = _strip_routine(case, ctx, c)
        if not fix:
            case.set_status(c.id, REJECTED, AGENT, "concedes: nothing but the routine component in this episode")
            return f"{c.id}: only routine signal; conceded"
        new_version(case, c, AGENT, fix)
        return f"revised {c.id}: {fix}"
    if "persistence" in text:
        # widen the episode by one window on each side if the neighbours carry signal
        sig = ctx.signals
        step = pd.Timedelta(minutes=ctx.minutes)
        ws, we = pd.Timestamp(c.window_start), pd.Timestamp(c.window_end)
        near = sig[(sig["window_start"] >= ws - step) & (sig["window_start"] < we + step) & (sig["strength"] >= MIN_STRENGTH * 0.5)] if not sig.empty else sig
        if ":" in str(c.scope) and not near.empty:
            near = near[near["scope"] == c.scope]  # an entity's episode grows only with its own signal
        if not near.empty:
            c.window_start = str(min(ws, near["window_start"].min()))
            c.window_end = str(max(we, near["window_start"].max() + step))
            fixes.append(f"widened episode to {c.window_start}..{c.window_end} with weaker neighbouring signal")
    if "evidence" in text or "contradiction" in text:
        # re-cite ONLY records on the claim's own scope and inside its window (never fall back to other services)
        df = ctx.parsed
        slack = pd.Timedelta(minutes=ctx.minutes)
        ws, we = pd.Timestamp(c.window_start), pd.Timestamp(c.window_end)
        win = df[(df[S.COL_TIMESTAMP] >= ws - slack) & (df[S.COL_TIMESTAMP] < we + slack)]
        on = win[scope_mask(win, c.scope)] if c.scope != "system" else win
        on_ids = set(on[S.COL_LINE_ID].astype(int))
        bad = [int(i) for i in on.loc[on["severe"] | on["failure"] | on["warning"], S.COL_LINE_ID].head(5)]
        sig_on = [int(i) for i in c.data.get("signal_line_ids", []) if int(i) in on_ids]
        rare = [int(i) for i in on.loc[on["rare"], S.COL_LINE_ID].head(3)]
        kept = [i for i in c.evidence_line_ids if i in on_ids]
        new = list(dict.fromkeys(bad + sig_on + rare + kept))[:10]
        if new and new != c.evidence_line_ids:
            dropped = len([i for i in c.evidence_line_ids if i not in on_ids])
            c.evidence_line_ids = new
            fixes.append(f"re-cited {len(new)} record(s) on {c.scope} inside the window"
                         + (f", dropped {dropped} off-scope/out-of-window" if dropped else ""))
    if "rhythm" in text or "agreement" in text:
        prof = bad_rate_profile(ctx, c.scope, pd.Timestamp(c.window_start), pd.Timestamp(c.window_end), include_rare=True)
        rar = scope_rarity(ctx, c.scope, float(c.data.get("score", c.confidence)))
        prof.update(rar)
        c.data["alt_baseline"] = prof
        if prof["ratio"] >= 2.0 or rar["share"] <= 0.03:
            bump(c, +0.05)
            fixes.append(f"alternative baseline backs it: {prof['inside']} trouble records vs {prof['expected']} expected, "
                         f"as strong on this scope in {rar['share']:.1%} of windows")
        else:
            bump(c, -0.1)
            fixes.append(f"alternative baseline is weak ({prof['inside']} vs {prof['expected']} expected, "
                         f"as strong in {rar['share']:.1%} of windows); confidence lowered")
    if not fixes:
        bump(c, -0.1)
        fixes.append("no new evidence found; confidence lowered")
    c.data["score"] = c.confidence
    new_version(case, c, AGENT, "; ".join(fixes))
    return f"revised {c.id}: " + "; ".join(fixes)


def _appeal_check(case: CaseFile, ctx: RunContext, c: Claim) -> str:
    """Back edge 6: the author files an appeal whenever it has an argument; the Commander judges it.

    Arguments: unweighed error/warning records in the claim's window, or unweighed rare-template records
    behind a strong signal (score >= 0.8) that passed at least one Skeptic check."""
    c.appeal_considered = True
    if c.appeal_used:
        case.set_status(c.id, REJECTED_FINAL, AGENT, "appeal already used")
        return f"{c.id}: rejection accepted (appeal used)"
    failed = [ch.name for ch in c.checks if not ch.ok]
    passed = [ch.name for ch in c.checks if ch.ok]
    bad_ev = window_lines(ctx, c.window_start, c.window_end, c.scope, exclude=c.evidence_line_ids, n=4, bad_only=True)
    rare_ev = window_lines(ctx, c.window_start, c.window_end, c.scope, exclude=c.evidence_line_ids + bad_ev, n=3)
    score = float(c.data.get("score", c.confidence) or 0)
    if bad_ev:
        argument = f"{len(bad_ev)} error/warning record(s) in the window were not weighed; contests {', '.join(failed) or 'the rejection'}"
        new_ev = bad_ev
    elif rare_ev and score >= 0.8 and passed:
        argument = (f"strong signal (score {score:.2f}) passed {', '.join(passed)}; {len(rare_ev)} rare record(s) "
                    f"not weighed; contests {', '.join(failed) or 'the rejection'}")
        new_ev = rare_ev
    else:
        case.set_status(c.id, REJECTED_FINAL, AGENT, "no argument to appeal with")
        return f"{c.id}: rejection accepted (no argument)"
    c.appeal_used = True
    ap = Appeal(id=short_id("AP"), claim_id=c.id, author=AGENT, new_evidence=new_ev, argument=argument)
    case.appeals.append(ap)
    case.set_status(c.id, APPEALED, AGENT, argument)
    return f"{c.id}: appealed to the Commander ({argument})"


# ---------------------------------------------------------------- rescan (back edge 2)
def _rescan(case: CaseFile, ctx: RunContext, req) -> str:
    hyp = case.claims.get(req.claim_id)
    service = req.payload.get("service", "")
    start, end = pd.Timestamp(req.payload["start"]), pd.Timestamp(req.payload["end"])
    sub_seconds = int(req.payload.get("sub_seconds", 20))
    tr = ctx.trouble()
    tr = tr[(tr[S.COL_TIMESTAMP] >= start - pd.Timedelta(minutes=ctx.minutes)) & (tr[S.COL_TIMESTAMP] < end) & tr["is_bad"]]
    tr = tr.assign(sub=tr[S.COL_TIMESTAMP].dt.floor(f"{sub_seconds}s"))
    onsets = tr.groupby(S.COL_COMPONENT)[S.COL_TIMESTAMP].min().sort_values()
    first_lines = tr.sort_values(S.COL_TIMESTAMP).drop_duplicates(S.COL_COMPONENT)
    per_sub = tr.groupby(["sub", S.COL_COMPONENT]).size().unstack(fill_value=0)
    detail = {
        "service": service, "sub_window_seconds": sub_seconds,
        "onset_order": [{"service": str(k), "onset": str(v)} for k, v in onsets.head(6).items()],
        "first_bad_lines": {str(r[S.COL_COMPONENT]): int(r[S.COL_LINE_ID]) for _, r in first_lines.iterrows()},
        "busiest_sub_window": str(per_sub.sum(axis=1).idxmax()) if not per_sub.empty else "",
        "service_lines": window_lines(ctx, str(start), str(end), service, n=6, bad_only=True),
    }
    if hyp is not None:
        hyp.data["rescan"] = detail
    case.post(REQ_REBUILD, AGENT, "investigator", req.claim_id, reason="rescan done")
    return f"rescanned {service or 'all services'} at {sub_seconds}s resolution; onset order " + \
        ", ".join(d["service"] for d in detail["onset_order"][:3])


# ---------------------------------------------------------------- dispute rerun (back edge 4)
def dispute_rerun(case: CaseFile, ctx: RunContext, dispute) -> str:
    a = case.claims[dispute.anomaly_claim]
    prof = bad_rate_profile(ctx, a.scope if a.scope != "system" else a.data.get("service", ""),
                            pd.Timestamp(a.window_start), pd.Timestamp(a.window_end), include_rare=True)
    prof.update(scope_rarity(ctx, a.scope, float(a.data.get("score", a.confidence))))
    holds = prof["ratio"] >= 2.0 or prof["share"] <= 0.03
    dispute.notes.append(f"Sentinel rerun with whole-run baseline: {prof['inside']} bad records vs {prof['expected']} "
                         f"expected (ratio {prof['ratio']}); anomaly {'holds' if holds else 'does not hold'}")
    a.data["dispute_rerun"] = {**prof, "holds": holds}
    dispute.stage = "forecaster_rerun"
    return dispute.notes[-1]


# ---------------------------------------------------------------- entry point
def run(case: CaseFile, focus: Dict[str, Any]) -> str:
    ctx = RunContext(case)
    if focus["type"] == "request":
        req = next(r for r in case.requests if r.id == focus["request_id"])
        req.status = "done"
        if req.kind == REQ_SCAN:
            if not case.ingest.get("schema_checked"):
                G.schema_validation(case, ctx)
                case.ingest["schema_checked"] = True
            since = pd.Timestamp(req.payload["since"]) if req.payload.get("since") else None
            made = scan(case, ctx, since)
            case.post(REQ_FORECAST, AGENT, "forecaster", reason="scan finished")
            req.result = f"{len(made)} anomaly claim(s)"
            return f"scanned visible log up to {case.visible_until or 'end'}: {len(made)} new anomaly claim(s)"
        if req.kind == REQ_RESCAN:
            req.result = _rescan(case, ctx, req)
            return req.result
        return f"ignored request {req.kind}"
    if focus["type"] == "dispute":
        d = next(x for x in case.disputes if x.id == focus["dispute_id"])
        return dispute_rerun(case, ctx, d)
    out = []
    for cid in focus["ids"]:
        c = case.claims[cid]
        if c.status in (CHALLENGED, REOPENED):
            out.append(_revise(case, ctx, c))
        elif c.status == REJECTED:
            out.append(_appeal_check(case, ctx, c))
    return " | ".join(out)
