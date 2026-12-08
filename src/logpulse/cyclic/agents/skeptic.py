"""Skeptic: re-runs every check on every new or revised claim; challenges, verifies or rejects.

Anomaly claims: the Doctor/Skeptic checks (persistence, agreement, rhythm,
noise, extreme) plus a contradiction check against the cited records.
Hypotheses: evidence requirement, onset order, falsification result, trouble
inside the incident, and an LLM critique whose objections only count when
they cite real, visible log records (the LLM cannot reject on opinion).
Forecasts: evidence, confidence vs drivers, and "risk without trouble".

A claim past the per-claim revision cap is rejected instead of challenged again.
"""

from __future__ import annotations

import json
from typing import Dict, List

import pandas as pd

from logpulse import state as S
from logpulse.cyclic import guardrails as G
from logpulse.cyclic import llm
from logpulse.cyclic.agents.common import bad_rate_profile, periodic_patterns, scope_mask
from logpulse.cyclic.agents.forecaster import detect_disputes
from logpulse.cyclic.casefile import (
    ANOMALY, CHALLENGED, FORECAST, HYPOTHESIS, REJECTED, REJECTED_FINAL, REOPENED, REQ_INVESTIGATE, SUPERSEDED, VERIFIED, CaseFile,
    Check, Claim,
)
from logpulse.cyclic.context import RunContext
from logpulse.detection.doctor import fuse_windows
from logpulse.detection.signals import EXTREME
from logpulse.detection.skeptic import (
    RHYTHM_PERCENTILE, ROUTINE_EVENT_SEVERE_SHARE, ROUTINE_WINDOW_SEVERE_RATE, SEVERE_CONFIRM_RATE,
)

AGENT = "skeptic"

CRITIC = """You are the Skeptic agent of an SRE incident team. You try to break a root-cause hypothesis.
Look ONLY for contradictions between the hypothesis and the given log records. Classify each objection:
  "onset_order"      the supposed root cause starts AFTER the service it supposedly affects
  "routine_evidence" the cited root-cause records are routine: no error, warning, failure or exception
  "missing_effect"   the predicted downstream effect does not appear
  "other"            anything else
Each objection must cite the record ids (integers) that show it.
Return {"contradictions": [{"type": str, "why": str, "line_ids": [int]}]} or an empty list."""


# ---------------------------------------------------------------- anomaly
def _check_anomaly(case: CaseFile, ctx: RunContext, c: Claim) -> tuple[str, List[Check]]:
    feat = ctx.features
    sig = ctx.signals
    fused_all = (fuse_windows(sig)["fused"] if not sig.empty else pd.Series(dtype=float)).reindex(feat.index, fill_value=0.0)
    hours = pd.Series(feat.index.hour, index=feat.index)
    sev_share = ctx.severe_share()
    minutes = ctx.minutes
    start, end = pd.Timestamp(c.window_start), pd.Timestamp(c.window_end)
    peak = pd.Timestamp(c.data.get("peak_window", c.window_start))
    episode = feat.loc[start: end - pd.Timedelta(minutes=minutes)]
    if episode.empty:
        return REJECTED, [Check(name="visible", ok=False, detail="episode is outside the visible log")]
    row = feat.loc[peak] if peak in feat.index else episode.iloc[-1]
    req_persist = 2 if len(feat) >= 40 else 1
    checks: List[Check] = []

    n_win = len(episode)
    persistent = n_win >= req_persist
    checks.append(Check(name="persistence", ok=persistent, detail=f"{n_win} window(s), needs {req_persist}"))
    kinds = sorted({s["signal"] for s in c.data.get("signals", [])})
    mix_ev, rare_ev = _episode_events(ctx, start, end)
    # a message-mix shift driven by the very rare line the rare-template detector already counted
    # is one piece of evidence seen twice, not two detectors agreeing
    echo = "template_mix" in kinds and "rare_template" in kinds and bool(mix_ev & rare_ev)
    n_indep = len(kinds) - int(echo)
    agree = n_indep >= 2
    checks.append(Check(name="agreement", ok=agree, detail=f"{n_indep} independent signal(s) {kinds}, needs 2"
                        + (" (message mix only echoes the rare line)" if echo else "")))
    score = float(c.data.get("score", c.confidence))
    comparable = fused_all[hours == peak.hour] if (hours == peak.hour).sum() >= 4 else fused_all
    pct = float((comparable < score).mean()) if len(comparable) else 0.0
    alt = c.data.get("alt_baseline", {})
    beyond = bool(pct >= RHYTHM_PERCENTILE or alt.get("ratio", 0) >= 2.0 or (alt and alt.get("share", 1.0) <= 0.03))
    checks.append(Check(name="rhythm", ok=beyond, detail=f"score {score:.2f} beats {pct:.0%} of comparable windows"
                        + (f"; whole-run baseline ratio {alt.get('ratio')}" if alt else "")))
    top_share = float(row["top_event_share"])
    noisy = (top_share >= case_cfg(ctx)["noisy_template_share"] and sev_share.get(int(row["top_event"]), 1.0) < ROUTINE_EVENT_SEVERE_SHARE
             and row["severe_rate"] < ROUTINE_WINDOW_SEVERE_RATE and kinds in (["template_mix"], ["volume"], ["template_mix", "volume"]))
    checks.append(Check(name="noise", ok=not noisy, detail=f"top template share {top_share:.0%}"))
    periodic, period_txt = _periodic(ctx, c)
    checks.append(Check(name="periodicity", ok=not periodic, detail=period_txt))
    routine_mix = False
    if kinds and set(kinds) <= _MIX_ONLY and ":" not in str(c.scope):
        routine_mix, mix_txt, routine_ev = _routine_drivers(ctx, start, mix_ev | rare_ev)
        checks.append(Check(name="routine_drivers", ok=not routine_mix, detail=mix_txt))
        if routine_mix:
            c.data["routine_events"] = sorted(routine_ev)
    others = [s for s in c.data.get("signals", []) if not (s["signal"] == _SIG_OF_TYPE.get(c.data.get("type"), "") and periodic)]
    routine_only = periodic and not any(s["strength"] >= 0.5 for s in others) and not c.data.get("other_rows")
    strongest = max((s["strength"] for s in c.data.get("signals", [])), default=0.0)
    extreme = strongest >= EXTREME
    checks.append(Check(name="extreme", ok=extreme, detail=f"strongest {strongest:.2f}, confirms alone at {EXTREME}"))

    # contradiction check: do the cited records say what the claim says?
    rows = ctx.lines(c.evidence_line_ids)
    tr_ids = set(ctx.trouble()[S.COL_LINE_ID].astype(int))
    sig_ids = set(c.data.get("signal_line_ids", []))
    troubled = [int(i) for i in rows[S.COL_LINE_ID] if int(i) in tr_ids or int(i) in sig_ids]
    slack = pd.Timedelta(minutes=minutes)
    in_time = rows[(rows[S.COL_TIMESTAMP] >= start - slack) & (rows[S.COL_TIMESTAMP] < end + slack)]
    in_scope = rows[scope_mask(rows, c.scope)] if c.scope != "system" else rows
    contra = []
    if rows.empty:
        contra.append("no cited record exists")
    if not rows.empty and not troubled:
        contra.append("cited records are all routine (no error/warning/rare template)")
    if len(in_time) < len(rows):
        contra.append(f"{len(rows) - len(in_time)} cited record(s) fall outside the claimed window")
    if c.scope != "system" and in_scope.empty and not rows.empty:
        contra.append(f"no cited record belongs to scope {c.scope}")
    ok_contra = case.guard(AGENT, "contradiction_check", not contra, "; ".join(contra) or "cited records support the claim", c.id)
    checks.append(Check(name="contradiction", ok=ok_contra, detail="; ".join(contra) or "consistent evidence"))

    passes = int(persistent) + int(agree) + int(beyond)
    if routine_mix:
        verdict = REJECTED  # nothing but routine traffic moved: re-citing evidence cannot change that
    elif not ok_contra:
        verdict = CHALLENGED
    elif noisy or routine_only:
        verdict = REJECTED
    elif periodic:
        verdict = CHALLENGED  # strip the routine component and re-submit what is left
    elif passes >= 2 and c.revisions >= 1 and not (extreme or passes == 3):
        verdict = VERIFIED  # the original Skeptic's "downgraded": active, with a confidence penalty
        if not c.data.get("downgraded"):
            c.data["downgraded"] = True
            c.confidence = round(c.confidence * 0.85, 3)
    elif extreme or passes == 3 or (passes == 2 and float(row["severe_rate"]) >= SEVERE_CONFIRM_RATE):
        verdict = VERIFIED
    elif passes >= 1:
        verdict = CHALLENGED
    else:
        verdict = REJECTED
    return verdict, checks


_MIX_ONLY = {"template_mix", "rare_template"}
STEADY_PRESENCE = 0.9  # an event logged in >= 90 % of windows is background traffic


def _episode_events(ctx: RunContext, start: pd.Timestamp, end: pd.Timestamp) -> tuple[set, set]:
    """(events driving a message-mix signal, events of a rare-template signal) inside the episode."""
    sig = ctx.signals
    mix, rare = set(), set()
    if sig.empty:
        return mix, rare
    ws = pd.to_datetime(sig["window_start"])
    for name, detail in zip(sig.loc[(ws >= start) & (ws < end), "signal"], sig.loc[(ws >= start) & (ws < end), "detail"]):
        d = json.loads(detail)
        if name == "template_mix":
            mix |= {int(e) for e in d.get("driver_events", [])}
        elif name == "rare_template":
            rare |= {int(e) for e in d.get("events", {})}
    return mix, rare


def _routine_drivers(ctx: RunContext, start: pd.Timestamp, events: set) -> tuple[bool, str, set]:
    """Is every message type behind a system-wide mix/rare claim routine?

    Routine = steady background (logged in most windows: its count wobbles with load), or a
    recurring isolated line (seen before this episode, never more than 2 per window, never ERROR
    or worse): a once-per-cycle warning that keeps its rate is background, a burst or a first-ever
    occurrence is news.
    """
    if not events:
        return False, "no driver events to judge", set()
    df = ctx.parsed
    win = df[S.COL_TIMESTAMP].dt.floor(f"{ctx.minutes}min")
    n_win = max(1, int(win.nunique()))
    why = []
    for e in sorted(events):
        m = df[S.COL_EVENT_ID] == e
        if not m.any():
            return False, f"event {e} is not in the visible log", set()
        pres = win[m].nunique() / n_win
        if pres >= STEADY_PRESENCE:
            why.append(f"event {e} is steady background ({pres:.0%} of windows)")
            continue
        occ = df[m]
        earlier = int((occ[S.COL_TIMESTAMP] < start).sum())
        burst = int(win[m].value_counts().max())
        severe = bool(occ[S.COL_LEVEL].isin(S.SEVERE_LEVELS).any())
        if earlier and burst <= 2 and not severe:
            why.append(f"event {e} is a recurring isolated {occ[S.COL_LEVEL].iloc[0]} line ({earlier}x before this episode, "
                       f"never more than {burst} per window)")
            continue
        return False, (f"event {e} is news: " + ("first occurrence" if not earlier else "burst" if burst > 2 else "ERROR-level")), set()
    return True, "only routine traffic moved: " + "; ".join(why), set(events)


_SIG_OF_TYPE = {"error_spike": "error_rate", "rare_template_burst": "rare_template", "param_outlier": "param_outlier",
                "template_mix": "template_mix", "volume_shift": "volume"}


def _periodic(ctx: RunContext, c: Claim) -> tuple[bool, str]:
    """A pattern that recurs on the same scope at a near-constant interval is a routine job, not an incident."""
    sig = _SIG_OF_TYPE.get(c.data.get("type"), "")
    p = periodic_patterns(ctx).get((c.scope, sig))
    if not p:
        return False, f"no recurring {sig} schedule on {c.scope}"
    return True, f"{p['episodes']} {sig} episodes on {c.scope} every ~{p['period_min']} min (spacing CV {p['cv']}): routine schedule"


def case_cfg(ctx: RunContext) -> dict:
    return ctx.cfg["skeptic"]


# ---------------------------------------------------------------- hypothesis
def _llm_critique(case: CaseFile, ctx: RunContext, h: Claim) -> List[Check]:
    key = f"v{h.version}"
    if h.data.get("llm_critique_version") == key or not llm.llm_available():
        return []
    h.data["llm_critique_version"] = key
    test = h.data.get("prediction_test") or {}
    effect_ids = test.get("effect_line_ids", [])
    facts = {"hypothesis": h.statement, "root_cause_onset": h.data.get("earliest_onset"), "prediction": h.data.get("prediction"),
             "prediction_test": test, "candidates": h.data.get("candidates"),
             "root_cause_records": ctx.evidence_text(h.evidence_line_ids, 8), "effect_records": ctx.evidence_text(effect_ids, 4)}
    ans = llm.chat_json(case, AGENT, CRITIC, json.dumps(facts, default=str), max_tokens=900)
    out: List[Check] = []
    advisory: List[str] = []
    for obj in (ans or {}).get("contradictions", [])[:4]:
        ids = [int(i) for i in obj.get("line_ids", []) if str(i).isdigit()]
        why = str(obj.get("why", ""))[:200]
        real = ctx.existing_ids(ids)
        if not real or len(real) != len(ids):
            case.guard(AGENT, "contradiction_check", False, f"LLM objection ignored (invalid citation L{ids}): {why}", h.id)
            continue
        confirmed, how = _verify_objection(ctx, h, str(obj.get("type", "other")), sorted(real))
        case.guard(AGENT, "contradiction_check", confirmed,
                   f"LLM objection [{obj.get('type')}] {'CONFIRMED by code' if confirmed else 'not confirmed by code (advisory)'}: {how} | {why}", h.id)
        if confirmed:
            out.append(Check(name="llm_contradiction", ok=False, detail=f"{obj.get('type')}: {how} (L{sorted(real)})"))
        else:
            advisory.append(f"{obj.get('type')}: {why}")
    h.data["llm_critique"] = {"objections": len((ans or {}).get("contradictions", [])), "confirmed": len(out), "advisory": advisory}
    return out


def _verify_objection(ctx: RunContext, h: Claim, kind: str, ids: List[int]) -> tuple[bool, str]:
    """LLM proposes, code verifies: only objections plain code can confirm may block a claim."""
    rows = ctx.lines(ids)
    if kind == "onset_order":
        cause = rows[rows[S.COL_COMPONENT].astype(str) == h.scope]
        other = rows[rows[S.COL_COMPONENT].astype(str) != h.scope]
        if cause.empty or other.empty:
            return False, "needs records of both the root cause and another service"
        bad_other = other[other["severe"] | other["failure"] | other["warning"] | other["rare"]]
        if bad_other.empty:
            return False, "the other service's cited records show no trouble"
        first_other, first_cause = bad_other[S.COL_TIMESTAMP].min(), pd.Timestamp(h.data.get("earliest_onset"))
        return bool(first_other < first_cause), f"other-service trouble at {first_other} vs root-cause onset {first_cause}"
    if kind == "routine_evidence":
        cause = rows[rows[S.COL_COMPONENT].astype(str) == h.scope]
        if cause.empty:
            return False, "no cited record of the root-cause service"
        troubled = cause[cause["severe"] | cause["failure"] | cause["warning"] | cause["rare"]]
        return troubled.empty, f"{len(troubled)}/{len(cause)} cited root-cause records are error/warning/failure/rare"
    if kind == "missing_effect":
        res = (h.data.get("prediction_test") or {}).get("result")
        return False, f"falsification test already recorded ({res}); its confidence effect is applied there"
    return False, "not a contradiction plain code can check"


def _check_hypothesis(case: CaseFile, ctx: RunContext, h: Claim) -> tuple[str, List[Check]]:
    checks: List[Check] = []
    ev_ok = G.evidence_requirement(case, h, ctx, agent=AGENT)
    checks.append(Check(name="evidence", ok=ev_ok, detail=f"{len(h.evidence_line_ids)} cited records"))
    span = h.data.get("incident_span", {})
    if span.get("start"):
        prof = bad_rate_profile(ctx, h.scope, pd.Timestamp(span["start"]), pd.Timestamp(span["end"]))
        inside = prof["inside"] >= 1
        checks.append(Check(name="trouble_in_incident", ok=inside,
                            detail=f"{h.scope} has {prof['inside']} bad records in the incident (expected {prof['expected']})"))
    test = h.data.get("prediction_test")
    if test:
        checks.append(Check(name="falsification", ok=test["result"] == "confirmed",
                            detail=f"prediction failed: {test['claim']}" if test["result"] != "confirmed" else test["claim"] + " held"))
        if test.get("first_effect_at"):
            onset_ok = pd.Timestamp(test["first_effect_at"]) >= pd.Timestamp(h.data["earliest_onset"])
            checks.append(Check(name="onset_order", ok=onset_ok,
                                detail=f"root cause onset {h.data['earliest_onset']} vs effect {test['first_effect_at']}"))
    contra = [c for c in checks if not c.ok and c.name in ("onset_order", "trouble_in_incident")]
    case.guard(AGENT, "contradiction_check", not contra, "; ".join(c.detail for c in contra) or "no contradiction in onset/trouble", h.id)
    checks += _llm_critique(case, ctx, h)
    conf_ok = h.confidence >= 0.3
    checks.append(Check(name="confidence_floor", ok=conf_ok, detail=f"confidence {h.confidence} (floor 0.3)"))
    hard = [c for c in checks if c.name != "falsification"]  # a failed prediction already cost confidence
    return (VERIFIED if all(c.ok for c in hard) else CHALLENGED), checks


# ---------------------------------------------------------------- forecast
def _check_forecast(case: CaseFile, ctx: RunContext, f: Claim) -> tuple[str, List[Check]]:
    checks: List[Check] = []
    level = f.data.get("level", "Low")
    if level != "Low":
        ok = bool(ctx.existing_ids(f.evidence_line_ids))
        checks.append(Check(name="evidence", ok=ok, detail=f"{len(f.evidence_line_ids)} cited records for a {level} forecast"))
    bound = float(f.data.get("risk_score", 0)) * case.forecaster_calibration + 0.1
    checks.append(Check(name="confidence_vs_drivers", ok=f.confidence <= bound,
                        detail=f"confidence {f.confidence} vs drivers allow {bound:.2f}"))
    no_trouble = level == "High" and f.data.get("bad_recent", 0) == 0 and f.data.get("anomaly_strength", 0) < 0.3
    checks.append(Check(name="contradiction", ok=not no_trouble, detail="High risk with no trouble in the lookback" if no_trouble else "drivers present"))
    case.guard(AGENT, "contradiction_check", not no_trouble, checks[-1].detail, f.id)
    return (VERIFIED if all(c.ok for c in checks) else CHALLENGED), checks


# ---------------------------------------------------------------- entry point
def run(case: CaseFile, focus: Dict) -> str:
    ctx = RunContext(case)
    summary = {VERIFIED: 0, CHALLENGED: 0, REJECTED: 0}
    for cid in focus["ids"]:
        c = case.claims[cid]
        fn = {ANOMALY: _check_anomaly, HYPOTHESIS: _check_hypothesis, FORECAST: _check_forecast}[c.kind]
        verdict, checks = fn(case, ctx, c)
        c.checks = checks
        failed = [f"{k.name}: {k.detail}" for k in checks if not k.ok]
        if verdict == CHALLENGED and c.revisions >= case.budget.max_revisions_per_claim:
            verdict = REJECTED
            failed.append(f"revision cap reached ({c.revisions})")
        if verdict == CHALLENGED:
            c.challenges = failed
        case.set_status(c.id, verdict, AGENT, "; ".join(failed) or "all checks pass")
        summary[verdict] += 1

    # A schedule is only visible once it has repeated: an anomaly verified while its pattern had
    # been seen twice may turn out to be the 3rd tick of a routine job. Re-examine it (once).
    reopened = 0
    for c in case.by_kind(ANOMALY, {VERIFIED}):
        if c.data.get("periodic_recheck"):
            continue
        periodic, txt = _periodic(ctx, c)
        if periodic:
            c.data["periodic_recheck"] = True
            c.challenges = [f"periodicity: {txt}"]
            case.guard(AGENT, "retro_periodicity", False, f"{c.id} was verified before its schedule was visible: {txt}", c.id)
            case.set_status(c.id, REOPENED, AGENT, f"re-examined: {txt}")
            reopened += 1

    # verified anomalies that no live hypothesis explains yet -> ask the Investigator
    verified_anoms = {c.id for c in case.by_kind(ANOMALY, {VERIFIED})}
    live_h = [h for h in case.by_kind(HYPOTHESIS) if h.status not in (REJECTED_FINAL, SUPERSEDED)]
    covered = set().union(*[set(h.data.get("covers", [])) for h in live_h]) if live_h else set()
    uncovered = verified_anoms - covered
    key = "|".join(sorted(uncovered)) + "#" + "|".join(sorted(case.rejected_services + case.ruled_out_services))
    tried = case.ingest.setdefault("investigate_keys", [])
    if uncovered and key not in tried and not any(r.kind == REQ_INVESTIGATE for r in case.open_requests("investigator")):
        tried.append(key)
        case.post(REQ_INVESTIGATE, AGENT, "investigator", reason=f"{len(uncovered)} unexplained verified anomalies")
    n_disp = detect_disputes(case, ctx)
    return f"checked {len(focus['ids'])} claim(s): {summary[VERIFIED]} verified, {summary[CHALLENGED]} challenged, " \
           f"{summary[REJECTED]} rejected" + (f"; {n_disp} dispute(s) opened" if n_disp else "")            + (f"; {reopened} verified claim(s) reopened as routine schedule" if reopened else "")
