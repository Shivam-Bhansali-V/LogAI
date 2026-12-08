"""Investigator: builds the root-cause hypothesis on a "precedes" graph learned from the log.

Back edges it drives or serves:
  2  asks the Sentinel for a finer rescan when the hypothesis is thin, then rebuilds
  3  attaches a testable prediction and asks the Forecaster to try to falsify it
  4  arbitrates Sentinel/Forecaster disputes
  5  answers Commander REOPENs
  7  proposes an alternative when the human rejects the recommended action
  8  re-evaluates its verified hypothesis when new log windows arrive
"""

from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Optional

import networkx as nx
import pandas as pd

from logpulse import state as S
from logpulse.correlation.detective import learn_precedes_graph, rank_root_causes
from logpulse.correlation.incidents import build_incidents_from_findings
from logpulse.cyclic import guardrails as G
from logpulse.cyclic import llm
from logpulse.cyclic.agents import memory
from logpulse.cyclic.agents.common import bump, new_version, window_lines
from logpulse.cyclic.casefile import (
    ANOMALY, APPEALED, AWAITING_DETAIL, CHALLENGED, HYPOTHESIS, NEW, REJECTED, REJECTED_FINAL, REOPENED, REQ_ALTERNATIVE,
    REQ_INVESTIGATE, REQ_REBUILD, REQ_REEVALUATE, REQ_RESCAN, REQ_TEST_PREDICTION, SUPERSEDED, VERIFIED, Appeal, CaseFile,
    Claim, short_id,
)
from logpulse.cyclic.context import RunContext

AGENT = "investigator"
THIN_MARGIN = 0.05

SYSTEM = """You are the Investigator agent of an SRE incident team. You explain a root-cause hypothesis
that was computed from logs. Use ONLY the FACTS. Cite log records as L<line_id> exactly as given.
Never invent numbers, services, timestamps or line ids: a plain-code Verifier deletes any sentence it
cannot back up and sends you its critique. Write 3-5 short sentences: the suspected root cause and
why (onset order, downstream services), the key evidence lines, and the testable prediction."""


# ---------------------------------------------------------------- analysis
def _active_hypothesis(case: CaseFile) -> Optional[Claim]:
    hs = [c for c in case.by_kind(HYPOTHESIS) if c.status not in (REJECTED_FINAL, SUPERSEDED, REJECTED, APPEALED)]
    return hs[-1] if hs else None


def _rank(case: CaseFile, ctx: RunContext) -> Dict[str, Any]:
    verified = [c for c in case.by_kind(ANOMALY, {VERIFIED})]
    findings = [{"window_start": c.window_start, "window_end": c.window_end, "verdict": "confirmed", "score": c.confidence,
                 "peak_window": c.data.get("peak_window", c.window_start), "scope": c.scope, "type": c.data.get("type", ""),
                 "evidence_line_ids": c.evidence_line_ids, "evidence": [], "reasons": c.data.get("reasons", [])}
                for c in verified]
    incidents = build_incidents_from_findings(findings, gap_seconds=max(600, 2 * ctx.minutes * 60))
    trouble = ctx.trouble()
    # lines a verified anomaly cites are abnormal by verdict, even when INFO (slow spawns): without
    # them, a silent failure leaves only routine noise to rank and the wrong service wins
    # (entity-scoped claims only: they cite the abnormal lines themselves, not samples of a count)
    ev_ids = {int(i) for c in verified if ":" in str(c.scope) for i in c.evidence_line_ids}
    if ev_ids:
        p = ctx.parsed
        extra = p[p[S.COL_LINE_ID].isin(ev_ids) & ~p[S.COL_LINE_ID].isin(trouble[S.COL_LINE_ID])].copy()
        if not extra.empty:
            extra["window"] = extra[S.COL_TIMESTAMP].dt.floor(f"{ctx.minutes}min")
            extra["is_bad"] = True
            trouble = pd.concat([trouble, extra])
        trouble.loc[trouble[S.COL_LINE_ID].isin(ev_ids), "is_bad"] = True
    trouble["severe"] = trouble["is_bad"]
    trouble[S.COL_COMPONENT] = trouble[S.COL_COMPONENT].astype(str).replace("", "unknown")
    trouble["unit"] = trouble[S.COL_COMPONENT]
    grid = pd.DatetimeIndex(ctx.features.index)
    edges = learn_precedes_graph(trouble, "unit", grid, ctx.minutes)
    graph = nx.DiGraph()
    for e in edges:
        graph.add_edge(e["source"], e["target"], **{k: v for k, v in e.items() if k not in ("source", "target")})
    in_inc = pd.Series(False, index=trouble.index)
    for inc in incidents:
        in_inc |= (trouble[S.COL_TIMESTAMP] >= pd.Timestamp(inc["start"])) & (trouble[S.COL_TIMESTAMP] < pd.Timestamp(inc["end"]))
    focus = trouble[in_inc] if in_inc.any() else trouble[trouble["severe"]]
    ranked = rank_root_causes(focus, "unit", graph, ctx.template_names())
    names = ctx.template_names()
    templates = sorted({names.get(int(e), "") for e in focus[S.COL_EVENT_ID].unique()} - {""})
    return {"incidents": incidents, "edges": edges, "ranked": ranked, "covers": [c.id for c in verified],
            "templates": templates, "focus_lines": int(len(focus))}


def _prediction(top: dict, edges: List[dict], ranked: List[dict], minutes: int) -> Dict[str, Any]:
    affected = {r["service"] for r in ranked}
    outs = sorted([e for e in edges if e["source"] == top["service"] and e["target"] in affected],
                  key=lambda e: (-e["lift"], -e["support"]))
    if outs:
        e = outs[0]
        within = max(minutes, int(math.ceil(e["lag_seconds"] / 60.0)) + minutes)
        return {"cause": top["service"], "effect": e["target"], "within_minutes": within,
                "cause_onset": top["earliest_onset"], "basis": f"learned edge lift {e['lift']}, support {e['support']}"}
    others = [r for r in ranked if r["service"] != top["service"]]
    if others:
        return {"cause": top["service"], "effect": others[0]["service"], "within_minutes": 2 * minutes,
                "cause_onset": top["earliest_onset"], "basis": "next affected service in the incident (no learned edge)"}
    return {}


def _confidence(top: dict, margin: float, mem_boost: float) -> float:
    return round(min(0.95, 0.35 + 0.3 * min(1.0, margin * 5) + 0.2 * float(top["root_cause_score"]) + mem_boost), 3)


def _excluded(case: CaseFile) -> List[str]:
    return list(dict.fromkeys(case.rejected_services + case.ruled_out_services))


def _pick(ranked: List[dict], exclude: List[str]) -> tuple[Optional[dict], float]:
    pool = [r for r in ranked if r["service"] not in exclude]
    if not pool:
        return None, 0.0
    margin = pool[0]["root_cause_score"] - (pool[1]["root_cause_score"] if len(pool) > 1 else 0.0)
    return pool[0], round(float(margin), 4)


def _evidence_loop(case: CaseFile, ctx: RunContext, h: Claim) -> None:
    """Self-correction on the evidence requirement guardrail: drop unknown ids, revisit the log, re-check."""
    iters = []
    for i in range(case.budget.max_self_corrections + 1):
        ok = G.evidence_requirement(case, h, ctx)
        iters.append({"iteration": i + 1, "ok": ok, "evidence": len(h.evidence_line_ids)})
        if ok:
            break
        keep = sorted(ctx.existing_ids(h.evidence_line_ids))
        inc = h.data.get("incident_span", {})
        extra = window_lines(ctx, inc.get("start", ctx.parsed[S.COL_TIMESTAMP].min()), inc.get("end", case.visible_until or ctx.parsed[S.COL_TIMESTAMP].max()),
                             h.scope, exclude=keep, n=5, bad_only=True)
        h.evidence_line_ids = list(dict.fromkeys(keep + extra))
    case.self_corrections.append({"agent": AGENT, "claim": h.id, "round": case.round, "guardrail": "evidence_requirement",
                                  "iterations": len(iters), "corrected": len(iters) > 1, "trace": iters})


def _narrate(case: CaseFile, ctx: RunContext, h: Claim) -> None:
    key = f"{h.scope}|{h.data.get('earliest_onset')}|{json.dumps(h.data.get('prediction', {}), sort_keys=True)}|{len(h.evidence_line_ids)}"
    if h.data.get("narrated_key") == key:
        return
    h.data["narrated_key"] = key
    facts = {
        "root_cause": h.scope, "confidence": h.confidence, "margin_over_next": h.data.get("margin"),
        "candidates": h.data.get("candidates", []), "downstream_services": h.data.get("downstream", []),
        "earliest_onset": h.data.get("earliest_onset"), "prediction": h.data.get("prediction", {}),
        "prediction_test": h.data.get("prediction_test", {}), "rescan": h.data.get("rescan", {}),
        "evidence_lines": ctx.evidence_text(h.evidence_line_ids, 6),
    }

    def fallback() -> str:
        p = h.data.get("prediction", {})
        ev = ", ".join(f"L{i}" for i in h.evidence_line_ids[:3])
        txt = f"Suspected root cause: {h.scope}, first trouble at {h.data.get('earliest_onset')}."
        if ev:
            txt += f" Key evidence: {ev}."
        if p:
            txt += f" If this is right, {p['effect']} degrades within {p['within_minutes']} min of that onset."
        return txt

    res = llm.self_correcting_text(case, AGENT, ctx.cfg, SYSTEM,
                                   "Explain this root-cause hypothesis for the incident report.", facts, fallback, max_tokens=700)
    h.data["narrative"] = res["text"]
    h.data["narrative_source"] = res["source"]
    h.data["narrative_loop"] = res["loop"]


def _fill(case: CaseFile, ctx: RunContext, h: Claim, analysis: Dict[str, Any], top: dict, margin: float, mem_boost: float) -> None:
    inc = analysis["incidents"]
    h.scope = top["service"]
    h.confidence = _confidence(top, margin, mem_boost)
    h.evidence_line_ids = list(dict.fromkeys(top["evidence_line_ids"] + h.data.get("rescan", {}).get("service_lines", [])))[:10]
    h.statement = f"{top['service']} is the root cause (score {top['root_cause_score']}, margin {margin})"
    if inc:
        h.window_start, h.window_end = str(inc[0]["start"]), str(inc[-1]["end"])
    tried = h.data.get("tried", [])
    h.data.update({
        "root_cause_score": top["root_cause_score"], "margin": margin, "earliest_onset": top["earliest_onset"],
        "downstream": top.get("downstream_services", []), "rationale": top.get("rationale", ""),
        "candidates": [{"service": r["service"], "score": r["root_cause_score"]} for r in analysis["ranked"][:4]],
        "prediction": _prediction(top, analysis["edges"], analysis["ranked"], ctx.minutes),
        "covers": analysis["covers"], "incidents": len(inc), "templates": analysis["templates"][:60],
        "incident_span": {"start": h.window_start, "end": h.window_end},
        "tried": list(dict.fromkeys(tried + [top["service"]])),
    })
    h.data.pop("prediction_test", None)
    h.params = {"horizon_windows": 2, "min_lift": 1.5, "visible_until": case.visible_until, "excluded": _excluded(case)}
    _evidence_loop(case, ctx, h)


def _memory_boost(case: CaseFile, ctx: RunContext, top: dict, templates: List[str]) -> float:
    hits = memory.recall(case, ctx, templates)
    return 0.05 if any(m["root_cause"] == top["service"] for m in hits) else 0.0


def _after_build(case: CaseFile, h: Claim) -> str:
    thin = h.data["margin"] < THIN_MARGIN or len(h.evidence_line_ids) < 3
    if thin and not h.data.get("rescanned"):
        h.data["rescanned"] = True
        case.set_status(h.id, AWAITING_DETAIL, AGENT, f"thin hypothesis (margin {h.data['margin']}); asking Sentinel for a finer rescan")
        span = h.data["incident_span"]
        case.post(REQ_RESCAN, AGENT, "sentinel", h.id, service=h.scope, start=span["start"] or case.visible_until,
                  end=span["end"] or case.visible_until, sub_seconds=20)
        return f"hypothesis {h.id} ({h.scope}) is thin: requested Sentinel rescan"
    if h.data.get("prediction"):
        case.post(REQ_TEST_PREDICTION, AGENT, "forecaster", h.id)
    return f"hypothesis {h.id}: {h.statement}"


# ---------------------------------------------------------------- handlers
def investigate(case: CaseFile, ctx: RunContext) -> str:
    analysis = _rank(case, ctx)
    current = _active_hypothesis(case)
    top, margin = _pick(analysis["ranked"], _excluded(case))
    if top is None:
        return "no root-cause candidate left (all ranked candidates ruled out)"
    boost = _memory_boost(case, ctx, top, analysis["templates"])
    if current is not None:
        if current.scope == top["service"] and current.status == VERIFIED:
            current.data["covers"] = analysis["covers"]
            return f"hypothesis {current.id} still holds with {len(analysis['covers'])} verified anomalies"
        _fill(case, ctx, current, analysis, top, margin, boost)
        _narrate(case, ctx, current)
        if current.status in (NEW, AWAITING_DETAIL):
            return _after_build(case, current)
        new_version(case, current, AGENT, f"rebuilt on {len(analysis['covers'])} verified anomalies")
        return _after_build(case, current)
    h = Claim(id=short_id("H"), kind=HYPOTHESIS, author=AGENT, status=NEW)
    _fill(case, ctx, h, analysis, top, margin, boost)
    case.add_claim(h)
    _narrate(case, ctx, h)
    return _after_build(case, h)


def rebuild(case: CaseFile, ctx: RunContext, h: Claim) -> str:
    """After the rescan: the finer onset order may move the root cause."""
    rescan = h.data.get("rescan", {})
    analysis = _rank(case, ctx)
    ranked = analysis["ranked"]
    order = [o["service"] for o in rescan.get("onset_order", [])]
    cand = {r["service"]: r for r in ranked if r["service"] not in _excluded(case)}
    note = "rescan kept the root cause"
    top, margin = _pick(ranked, _excluded(case))
    earliest = next((s for s in order if s in cand), None)
    if earliest and top and earliest != top["service"] and cand[earliest]["root_cause_score"] >= top["root_cause_score"] - 0.1:
        top = cand[earliest]
        margin = round(max(margin, 0.06), 4)
        note = f"rescan at {rescan.get('sub_window_seconds')}s shows {earliest} starts first; switched root cause"
    if top is None:
        return "nothing to rebuild"
    _fill(case, ctx, h, analysis, top, margin, _memory_boost(case, ctx, top, analysis["templates"]))
    if rescan.get("service_lines"):
        bump(h, +0.05)
    _narrate(case, ctx, h)
    new_version(case, h, AGENT, note, count=False)
    if h.data.get("prediction"):
        case.post(REQ_TEST_PREDICTION, AGENT, "forecaster", h.id)
    return f"rebuilt {h.id}: {note} -> {h.scope}"


def revise(case: CaseFile, ctx: RunContext, h: Claim, exclude_extra: Optional[List[str]] = None, why: str = "") -> str:
    text = (" ".join(h.challenges) + " " + why).lower()
    analysis = _rank(case, ctx)
    switch = any(k in text for k in ("prediction failed", "onset", "contradiction", "human", "alternative", "conflict"))
    exclude = _excluded(case) + (exclude_extra or [])
    if switch:
        exclude += h.data.get("tried", [])
    top, margin = _pick(analysis["ranked"], exclude)
    if top is None and switch:  # every candidate was tried and contradicted: concede instead of looping
        case.set_status(h.id, REJECTED, AGENT, "author concedes: every ranked candidate was tried and contradicted")
        return f"{h.id}: no untried candidate left; author concedes"
    if top is None:
        top, margin = _pick(analysis["ranked"], _excluded(case))
        if top is None:
            case.set_status(h.id, REJECTED, AGENT, "no candidate left")
            return f"{h.id}: no candidate left"
        note = "kept root cause, re-cited evidence"
        _fill(case, ctx, h, analysis, top, margin, 0.0)
    else:
        note = (f"switched root cause to {top['service']}" if top["service"] != h.scope else "re-cited evidence") + (f" ({why})" if why else "")
        _fill(case, ctx, h, analysis, top, margin, _memory_boost(case, ctx, top, analysis["templates"]))
    _narrate(case, ctx, h)
    new_version(case, h, AGENT, note)
    if h.data.get("prediction"):
        case.post(REQ_TEST_PREDICTION, AGENT, "forecaster", h.id)
    return f"revised {h.id}: {note}"


def reevaluate(case: CaseFile, ctx: RunContext, h: Claim) -> str:
    analysis = _rank(case, ctx)
    top, margin = _pick(analysis["ranked"], _excluded(case))
    if top is None:
        return f"{h.id}: no data to re-evaluate"
    if top["service"] == h.scope:
        bump(h, +0.03)
        h.data["covers"] = analysis["covers"]
        h.history.append({"round": case.round, "event": "reevaluated", "by": AGENT, "note": f"held on data up to {case.visible_until}"})
        return f"{h.id}: root cause {h.scope} held on new data"
    old = h.scope
    _fill(case, ctx, h, analysis, top, margin, 0.0)
    _narrate(case, ctx, h)
    new_version(case, h, AGENT, f"new data moved the root cause from {old} to {top['service']}")
    if h.data.get("prediction"):
        case.post(REQ_TEST_PREDICTION, AGENT, "forecaster", h.id)
    return f"{h.id}: new data moved root cause {old} -> {top['service']}"


def alternative(case: CaseFile, ctx: RunContext, h: Claim, note: str) -> str:
    """Human rejected the action: propose another root cause. LLM may reorder, but only among real candidates."""
    analysis = _rank(case, ctx)
    pool = [r for r in analysis["ranked"] if r["service"] not in case.rejected_services]
    choice = pool[0] if pool else None
    if pool and llm.llm_available():
        facts = {"operator_note": note, "rejected": case.rejected_services,
                 "candidates": [{"service": r["service"], "score": r["root_cause_score"], "rationale": r["rationale"]} for r in pool[:4]]}
        ans = llm.chat_json(case, AGENT, "You pick the most plausible alternative root cause from a fixed candidate list "
                            "after an operator rejected the previous one. Return {\"service\": <one of the candidates>, \"why\": <short>}.",
                            json.dumps(facts))
        names = {r["service"]: r for r in pool}
        if ans and ans.get("service") in names:
            ok = case.guard(AGENT, "evidence_requirement", True, f"LLM alternative {ans['service']} is a real ranked candidate")
            choice = names[ans["service"]] if ok else choice
            h.data["alternative_why"] = str(ans.get("why", ""))[:300]
        elif ans:
            case.guard(AGENT, "evidence_requirement", False, f"LLM proposed {ans.get('service')!r}, not a ranked candidate; ignored")
    if choice is None:
        if h.status == REOPENED:
            case.set_status(h.id, REJECTED, AGENT, "no alternative root cause exists")
        return f"{h.id}: no alternative root cause left after operator rejection"
    margin = round(choice["root_cause_score"] - (pool[1]["root_cause_score"] if len(pool) > 1 else 0.0), 4)
    _fill(case, ctx, h, analysis, choice, margin, 0.0)
    _narrate(case, ctx, h)
    new_version(case, h, AGENT, f"operator rejected the previous action ({note}); proposing {choice['service']}")
    if h.data.get("prediction"):
        case.post(REQ_TEST_PREDICTION, AGENT, "forecaster", h.id)
    return f"{h.id}: alternative root cause {choice['service']}"


def arbitrate(case: CaseFile, ctx: RunContext, dispute) -> str:
    """Back edge 4, last step: weigh the raw evidence; the losing claim is revised and goes back to the Skeptic."""
    a, f = case.claims[dispute.anomaly_claim], case.claims[dispute.forecast_claim]
    holds = a.data.get("dispute_rerun", {}).get("holds", False)
    level = f.data.get("level", "Low")
    if holds:
        f.data["level"] = "Medium" if level == "Low" else level
        f.data["risk_score"] = max(float(f.data.get("risk_score", 0.0)), 0.4)
        f.confidence = round(max(f.confidence, 0.45), 3)
        f.statement = f"{f.scope} risk {f.data['level']} for the next {f.data.get('horizon_minutes')} min (raised after arbitration)"
        new_version(case, f, AGENT, f"arbitration: raw evidence supports anomaly {a.id}")
        dispute.outcome = f"anomaly {a.id} upheld; forecast {f.id} raised and re-sent to the Skeptic"
    else:
        a.data["arbitration"] = "weak on raw evidence"
        bump(a, -0.2)
        new_version(case, a, AGENT, f"arbitration: raw evidence supports forecast {f.id}")
        dispute.outcome = f"forecast {f.id} upheld; anomaly {a.id} weakened and re-sent to the Skeptic"
    dispute.stage = "resolved"
    dispute.notes.append("Investigator arbitration: " + dispute.outcome)
    return dispute.outcome


def appeal_check(case: CaseFile, ctx: RunContext, h: Claim) -> str:
    h.appeal_considered = True
    rescan_lines = [i for i in h.data.get("rescan", {}).get("service_lines", []) if i not in h.evidence_line_ids]
    if not h.appeal_used and len(rescan_lines) >= 1:
        h.appeal_used = True
        ap = Appeal(id=short_id("AP"), claim_id=h.id, author=AGENT, new_evidence=rescan_lines,
                    argument=f"rescan found {len(rescan_lines)} more {h.scope} error records")
        case.appeals.append(ap)
        case.set_status(h.id, APPEALED, AGENT, ap.argument)
        return f"{h.id}: appealed with L{rescan_lines}"
    case.set_status(h.id, REJECTED_FINAL, AGENT, "no new evidence to appeal with")
    case.ruled_out_services = list(dict.fromkeys(case.ruled_out_services + [h.scope]))  # ruled out on this data
    case.post(REQ_INVESTIGATE, AGENT, "investigator", reason="previous hypothesis rejected")
    return f"{h.id}: rejection accepted; will investigate again"


# ---------------------------------------------------------------- entry point
def run(case: CaseFile, focus: Dict[str, Any]) -> str:
    ctx = RunContext(case)
    if focus["type"] == "dispute":
        return arbitrate(case, ctx, next(d for d in case.disputes if d.id == focus["dispute_id"]))
    if focus["type"] == "request":
        req = next(r for r in case.requests if r.id == focus["request_id"])
        req.status = "done"
        h = case.claims.get(req.claim_id) if req.claim_id else None
        if req.kind == REQ_INVESTIGATE:
            req.result = investigate(case, ctx)
        elif req.kind == REQ_REBUILD and h is not None:
            req.result = rebuild(case, ctx, h)
        elif req.kind == REQ_REEVALUATE and h is not None and h.status == VERIFIED:
            req.result = reevaluate(case, ctx, h)
        elif req.kind == REQ_ALTERNATIVE and h is not None:
            req.result = alternative(case, ctx, h, req.payload.get("note", ""))
        else:
            req.result = f"skipped {req.kind} ({h.status if h else 'no claim'})"
        return req.result
    out = []
    for cid in focus["ids"]:
        h = case.claims[cid]
        if h.status == CHALLENGED:
            out.append(revise(case, ctx, h))
        elif h.status == REOPENED:
            why = h.data.get("reopen_reason", "")
            if "confidence" in why and not h.data.get("deep_rescan"):
                # low confidence: go back for more detail before revising (Commander -> Investigator -> Sentinel)
                h.data["deep_rescan"] = True
                case.set_status(h.id, AWAITING_DETAIL, AGENT, f"Commander reopened ({why}); asking for a 10s rescan")
                span = h.data.get("incident_span", {})
                start = str(pd.Timestamp(span.get("start") or case.visible_until) - pd.Timedelta(minutes=ctx.minutes * 2))
                case.post(REQ_RESCAN, AGENT, "sentinel", h.id, service=h.scope, start=start,
                          end=span.get("end") or case.visible_until, sub_seconds=10)
                out.append(f"{h.id}: reopened for low confidence; requested deeper rescan")
            else:
                out.append(revise(case, ctx, h, why=why))
        elif h.status == REJECTED:
            out.append(appeal_check(case, ctx, h))
    return " | ".join(out)
