"""Commander: decides appeals, reviews the case (REOPEN), writes the validated final report.

REOPEN triggers (back edge 5):
  * the root-cause hypothesis is verified but below the confidence threshold
  * a recommendation would have no evidence to cite
  * two verified claims conflict (a verified anomaly vs a verified Low forecast on the same service and time)
Appeals (back edge 6): granted only with new, real evidence on the claim's own scope.
Report validation (Findings guardrail): the summary goes through the plain-code
Verifier in a self-correcting loop; unsupported sentences never reach the report.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from logpulse import state as S
from logpulse.config import load_dependencies_config
from logpulse.cyclic import guardrails as G
from logpulse.cyclic import llm
from logpulse.cyclic.agents.common import scope_mask
from logpulse.cyclic.casefile import (
    ANOMALY, APPEALED, FORECAST, HYPOTHESIS, REJECTED_FINAL, REOPENED, VERIFIED, CaseFile, Claim,
)
from logpulse.cyclic.context import RunContext
from logpulse.verify.verifier import verify_answer

AGENT = "commander"

SYSTEM = """You are the Commander of an SRE incident team writing the executive summary of a verified case.
Use ONLY the FACTS. Cite log records as L<line_id>. Never invent numbers, services, timestamps or ids:
a plain-code Verifier deletes unsupported sentences and returns its critique to you.
Write 4-6 sentences: what happened (verified anomalies), the root cause and how it was tested,
the forward risk, and the top recommended action. State the overall confidence."""


# ---------------------------------------------------------------- appeals (back edge 6)
def decide_appeals(case: CaseFile, ctx: RunContext) -> str:
    """Grant only when the appeal brings new error/warning records on the claim's own scope AND the
    rejection was not for a schedule-driven (periodic) pattern; anything else is denied with the reason."""
    out = []
    for ap in [a for a in case.appeals if a.status == "open"]:
        c = case.claims[ap.claim_id]
        new = [i for i in ap.new_evidence if i not in c.evidence_line_ids]
        real = ctx.existing_ids(new)
        rows = ctx.lines(sorted(real))
        scope = c.data.get("service", c.scope) if c.kind == ANOMALY else c.scope
        on_scope = rows[scope_mask(rows, c.scope) | (rows[S.COL_COMPONENT].astype(str) == scope)] if not rows.empty else rows
        bad = on_scope[on_scope["severe"] | on_scope["failure"] | on_scope["warning"]] if not on_scope.empty else on_scope
        failed = {ch.name for ch in c.checks if not ch.ok}
        if len(real) < len(new):
            ap.status, ap.decision_note = "denied", f"{len(new) - len(real)} cited line(s) do not exist in the log"
        elif "periodicity" in failed:
            ap.status, ap.decision_note = "denied", "rejected as a schedule-driven pattern; new records do not change that"
        elif "routine_drivers" in failed and bad[S.COL_EVENT_ID].isin(c.data.get("routine_events", [])).all():
            ap.status, ap.decision_note = "denied", "the only warnings cited are the recurring routine lines the Skeptic already weighed"
        elif len(bad) >= 1:
            ap.status, ap.decision_note = "granted", f"{len(bad)} new error/warning record(s) on {scope} were never weighed"
        else:
            ap.status, ap.decision_note = "denied", f"new evidence has no error/warning record on {scope} (rare templates alone are not enough)"
        if ap.status == "granted":
            c.evidence_line_ids = list(dict.fromkeys(c.evidence_line_ids + [int(x) for x in bad[S.COL_LINE_ID]]))
            c.confidence = round(max(0.3, c.confidence * 0.85), 3)
            case.set_status(c.id, VERIFIED, AGENT, f"appeal granted: {ap.decision_note}")
        else:
            case.set_status(c.id, REJECTED_FINAL, AGENT, f"appeal denied: {ap.decision_note}")
        case.guard(AGENT, "appeal_review", ap.status == "granted", f"{ap.id} on {c.id}: {ap.decision_note}", c.id)
        out.append(f"{ap.id} on {c.id}: {ap.status} ({ap.decision_note})")
    return "; ".join(out) or "no open appeal"


# ---------------------------------------------------------------- review (back edge 5)
def _reopen(case: CaseFile, c: Claim, reason: str) -> bool:
    if c.reopens >= case.budget.max_reopens_per_claim:
        case.guard(AGENT, "reopen_cap", False, f"{c.id} not reopened again ({reason})", c.id)
        return False
    c.reopens += 1
    c.data["reopen_reason"] = reason
    return case.set_status(c.id, REOPENED, AGENT, reason)


def review(case: CaseFile, ctx: RunContext) -> List[str]:
    if case.stop_reason:
        return []
    reasons = []
    hyps = case.by_kind(HYPOTHESIS, {VERIFIED})
    for h in hyps:
        if h.confidence < case.budget.confidence_threshold and _reopen(case, h, f"confidence {h.confidence} below threshold {case.budget.confidence_threshold}"):
            reasons.append(f"REOPEN {h.id}: low confidence")
        elif not h.evidence_line_ids and _reopen(case, h, "recommendation would lack evidence"):
            reasons.append(f"REOPEN {h.id}: no evidence for the recommendation")
    if len({h.scope for h in hyps}) > 1:
        weakest = min(hyps, key=lambda h: h.confidence)
        if _reopen(case, weakest, "conflicts with another verified root cause"):
            reasons.append(f"REOPEN {weakest.id}: conflicting root causes")
    for f in case.by_kind(FORECAST, {VERIFIED}):
        if f.data.get("level") != "Low" or f.data.get("scored"):
            continue
        for a in case.by_kind(ANOMALY, {VERIFIED}):
            if a.data.get("service", a.scope) == f.scope and a.confidence >= 0.6 and \
                    pd.Timestamp(a.window_end) >= pd.Timestamp(f.data["issued_at"]) - pd.Timedelta(minutes=5 * ctx.minutes):
                if _reopen(case, f, f"conflicts with verified anomaly {a.id} on {f.scope}"):
                    reasons.append(f"REOPEN {f.id}: conflicts with {a.id}")
                break
    return reasons


# ---------------------------------------------------------------- report
def _recommendations(case: CaseFile, anomalies: List[Claim], hyp: Claim | None, forecasts: List[Claim]) -> List[Dict[str, Any]]:
    playbooks = load_dependencies_config().get("playbooks", [])
    corpus = " ".join([a.data.get("type", "") + " " + " ".join(a.data.get("detectors", [])) + " " + " ".join(a.data.get("reasons", []))
                       for a in anomalies[:6]] + ([hyp.data.get("rationale", ""), "downstream" if hyp.data.get("downstream") else ""] if hyp else [])).lower()
    high = any(f.data.get("level") == "High" for f in forecasts)
    cite = (hyp.evidence_line_ids[:4] if hyp else []) or [i for a in anomalies[:2] for i in a.evidence_line_ids[:2]]
    recs = []
    for pb in playbooks:
        if pb["id"] == "PB-05":
            continue
        hits = sum(1 for t in pb.get("triggers", []) if t in corpus)
        if hits:
            target = hyp.scope if hyp else (anomalies[0].data.get("service", anomalies[0].scope) if anomalies else "system")
            recs.append({"playbook_id": pb["id"], "title": pb["name"], "target": target, "action": pb["action"],
                         "expected_impact": pb["expected_impact"], "priority": "High" if high else "Medium",
                         "confidence": round(min(0.95, float(pb.get("base_confidence", 0.75)) + 0.03 * hits) * (hyp.confidence if hyp else 0.6), 3),
                         "cited_line_ids": cite, "_hits": hits})
    recs.sort(key=lambda r: -r.pop("_hits"))
    if not recs:
        pb = next((p for p in playbooks if p["id"] == "PB-05"), {"id": "PB-05", "name": "Routine Monitoring", "action": "Continue monitoring.", "expected_impact": ""})
        recs = [{"playbook_id": pb["id"], "title": pb["name"], "target": "system", "action": pb["action"],
                 "expected_impact": pb.get("expected_impact", ""), "priority": "Low", "confidence": 0.8, "cited_line_ids": cite}]
    return recs[:3]


def write_report(case: CaseFile, ctx: RunContext) -> str:
    anomalies = sorted(case.by_kind(ANOMALY, {VERIFIED}), key=lambda c: -c.confidence)
    hyps = sorted(case.by_kind(HYPOTHESIS, {VERIFIED}), key=lambda c: -c.confidence)
    hyp = hyps[0] if hyps else None
    forecasts = sorted([f for f in case.by_kind(FORECAST, {VERIFIED}) if not f.data.get("scored")], key=lambda c: -c.confidence)
    recs = _recommendations(case, anomalies, hyp, forecasts)

    overall = hyp.confidence if hyp else (round(sum(a.confidence for a in anomalies[:5]) / max(1, len(anomalies[:5])), 3) if anomalies else 0.9)
    if case.stop_reason:
        overall = round(min(overall, 0.4), 3)
        case.low_confidence = True
    if not hyp and anomalies:
        overall = round(min(overall, 0.5), 3)

    facts = {
        "verified_anomalies": [{"id": a.id, "scope": a.scope, "service": a.data.get("service"), "window_start": a.window_start,
                                "window_end": a.window_end, "score": a.confidence, "type": a.data.get("type"),
                                "evidence": a.evidence_line_ids[:4]} for a in anomalies[:6]],
        "root_cause": None if not hyp else {"service": hyp.scope, "confidence": hyp.confidence, "earliest_onset": hyp.data.get("earliest_onset"),
                                            "downstream": hyp.data.get("downstream"), "prediction_test": hyp.data.get("prediction_test"),
                                            "evidence": hyp.evidence_line_ids[:6], "versions": hyp.version},
        "forecasts": [{"service": f.scope, "level": f.data.get("level"), "risk_score": f.data.get("risk_score"),
                       "horizon_minutes": f.data.get("horizon_minutes"), "probability": f.confidence} for f in forecasts[:4]],
        "forecast_scores": case.forecast_scores[-6:],
        "disputes": [{"scope": d.scope, "outcome": d.outcome} for d in case.disputes],
        "recommendations": [{"title": r["title"], "target": r["target"], "priority": r["priority"], "cites": r["cited_line_ids"]} for r in recs],
        "overall_confidence": overall,
        "stopped_early": case.stop_reason or None,
        "evidence_records": ctx.evidence_text(((hyp.evidence_line_ids[:4] if hyp else []) + [i for a in anomalies[:3] for i in a.evidence_line_ids[:2]]), 10),
    }

    def fallback() -> str:
        parts = [f"{len(anomalies)} anomaly episode(s) were verified."]
        if anomalies:
            a = anomalies[0]
            parts.append(f"The strongest is on {a.scope} from {a.window_start} (score {a.confidence})"
                         + (f", see L{a.evidence_line_ids[0]}." if a.evidence_line_ids else "."))
        if hyp:
            t = hyp.data.get("prediction_test", {})
            parts.append(f"Root cause: {hyp.scope} with confidence {hyp.confidence}"
                         + (f"; its prediction {t.get('result')}." if t else "."))
        if forecasts:
            parts.append(f"Forward risk: {forecasts[0].scope} is {forecasts[0].data.get('level')}.")
        parts.append(f"Top action: {recs[0]['title']}. Overall confidence {overall}.")
        return " ".join(parts)

    res = llm.self_correcting_text(case, AGENT, ctx.cfg, SYSTEM, "Write the executive summary.", facts, fallback, max_tokens=900)
    check = verify_answer(res["text"] + "\n" + "\n".join(f"{r['title']}." for r in recs), [{"tool": "case_facts", "output": facts}], ctx.cfg)
    case.guard("findings", "report_validation", check["dropped"] == 0,
               f"{len(check['claims'])} factual claims checked, {check['dropped']} unsupported" + (" (removed)" if check["dropped"] else ""))
    if check["dropped"]:
        titles = {f"{r['title']}." for r in recs}
        summary = " ".join(s for s in check["verified_answer"].split("\n") if s.strip() and s.strip() not in titles)
    else:
        summary = res["text"]
    cited = sorted({i for c in anomalies + hyps + forecasts for i in c.evidence_line_ids})
    integrity_ok = G.verify_integrity(case, ctx, cited)
    if not integrity_ok:
        overall = round(min(overall, 0.3), 3)
        case.low_confidence = True

    case.report = {
        "executive_summary": summary, "summary_source": res["source"], "overall_confidence": overall,
        "low_confidence": case.low_confidence, "stop_reason": case.stop_reason,
        "root_cause": facts["root_cause"], "anomalies": facts["verified_anomalies"], "forecasts": facts["forecasts"],
        "recommendations": recs, "report_validation": {"claims": len(check["claims"]), "unsupported": check["dropped"]},
        "integrity_ok": integrity_ok, "evidence": ctx.evidence_text(cited, 12),
    }
    case.report_ready = True
    case.advice_ready = False
    return f"report written (confidence {overall}, {check['dropped']} unsupported claim(s) removed, source {res['source']})"


def run(case: CaseFile, focus: Dict[str, Any]) -> str:
    ctx = RunContext(case)
    if focus["type"] == "appeals":
        return decide_appeals(case, ctx)
    reopened = review(case, ctx)
    if reopened:
        case.report_ready = False
        return "; ".join(reopened)
    return write_report(case, ctx)


def gate_decision(payload: Dict[str, Any]) -> Dict[str, Any]:
    """'Leave it to the Commander' at the human gate: a plain-code approval policy, no LLM.

    Approve only when the root cause clears the confidence threshold, the cited evidence still
    matches the raw log, and neither the report nor the brief carries unsupported claims.
    Otherwise reject once (the same back edge a human rejection fires) so the Investigator must
    propose an alternative; after that, accept the best available answer and say why.
    """
    conf = payload.get("confidence") or 0.0
    thr = payload.get("threshold", 0.55)
    concerns = []
    if not payload.get("integrity_ok", True):
        concerns.append("cited evidence failed the integrity check")
    if conf < thr:
        concerns.append(f"confidence {conf} is below the {thr} threshold")
    if payload.get("unsupported", 0):
        concerns.append(f"{payload['unsupported']} unsupported claim(s) were removed from the report")
    if payload.get("brief_verified") is False:
        concerns.append("the plain-language brief did not pass verification")
    if not concerns:
        return {"decision": "approve", "by": AGENT,
                "note": f"Commander approved: confidence {conf} >= {thr}, evidence intact, report and brief verified"}
    if payload.get("root_cause") and payload.get("rejections_so_far", 0) == 0:
        return {"decision": "reject", "by": AGENT,
                "note": "Commander rejected: " + "; ".join(concerns) + ". Find a better-supported cause."}
    return {"decision": "approve", "by": AGENT,
            "note": "Commander accepted the best available answer with caveats: " + "; ".join(concerns)}
