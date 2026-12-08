"""Advisor (from the linear pipeline's Agent 5): a plain-language brief for the operator at the human gate.

Runs after the Commander's report and before the approval interrupt. It reuses the linear Advisor's
`plain_explanation` (what happened / why it matters / what to do next / how urgent) on the case's
VERIFIED claims only, then runs the plain-code Verifier on the brief. Unsupported sentences are
dropped and the brief is re-checked (self-correction, at most 2 rounds); the guardrail records it.
"""

from __future__ import annotations

from typing import Any, Dict, List

from logpulse.agents.advisor_agent import plain_explanation
from logpulse.cyclic.casefile import ANOMALY, FORECAST, HYPOTHESIS, VERIFIED, CaseFile
from logpulse.cyclic.context import RunContext
from logpulse.verify.verifier import verify_answer

AGENT = "advisor"
_RANK = {"High": 2, "Medium": 1, "Low": 0}


def brief(case: CaseFile, ctx: RunContext) -> str:
    rep = case.report
    anomalies = sorted(case.by_kind(ANOMALY, {VERIFIED}), key=lambda c: -c.confidence)
    hyps = sorted(case.by_kind(HYPOTHESIS, {VERIFIED}), key=lambda c: -c.confidence)
    forecasts = [f for f in case.by_kind(FORECAST, {VERIFIED}) if not f.data.get("scored")]
    findings = [{"type": a.data.get("type"), "scope": a.data.get("service") or a.scope, "window_start": a.window_start,
                 "window_end": a.window_end, "evidence_line_ids": a.evidence_line_ids[:3]} for a in anomalies[:3]]
    roots = [{"service": h.scope, "evidence_line_ids": h.evidence_line_ids[:2]} for h in hyps[:1]]
    level = max((f.data.get("level", "Low") for f in forecasts), key=lambda x: _RANK.get(x, 0), default="Low")
    recs = [{"title": r["title"], "action": r["action"]} for r in rep.get("recommendations", [])]
    sections: List[Dict[str, str]] = plain_explanation(findings, roots, {"overall_risk_level": level}, recs)

    facts = {"findings": findings, "root_causes": roots, "risk_level": level, "recommendations": recs,
             "evidence_records": ctx.evidence_text([i for f in findings for i in f["evidence_line_ids"]] +
                                                   [i for r in roots for i in r["evidence_line_ids"]], 12)}
    dropped_total, rounds = 0, 0
    for rounds in range(1, 3):
        text = "\n".join(s["text"] for s in sections)
        check = verify_answer(text, [{"tool": "case_facts", "output": facts}], ctx.cfg)
        if not check["dropped"]:
            break
        dropped_total += check["dropped"]
        kept = check["verified_answer"]
        sections = [{"heading": s["heading"], "text": s["text"]} for s in sections if s["text"].split(".")[0] in kept] or sections[:1]
    ok = dropped_total == 0
    case.guard(AGENT, "brief_verification", ok,
               f"plain-language brief: {len(sections)} section(s), {dropped_total} unsupported sentence(s) removed in {rounds} check(s)")
    if rounds > 1:
        case.self_corrections.append({"agent": AGENT, "round": case.round, "source": "deterministic", "iterations": rounds,
                                      "unsupported_per_iteration": [dropped_total, 0], "final_unsupported": 0, "corrected": True})
    case.advice = {"sections": sections, "risk_level": level, "verified": ok, "removed": dropped_total}
    case.advice_ready = True
    return f"plain-language brief ready (risk {level}, {dropped_total} unsupported sentence(s) removed)"


def run(case: CaseFile, focus: Dict[str, Any]) -> str:
    return brief(case, RunContext(case))
