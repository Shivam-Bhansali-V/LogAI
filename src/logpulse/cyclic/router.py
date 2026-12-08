"""Router: plain code, no LLM. Reads the open items on the case file and picks the next agent.

Priority (first match wins):
  0. stop guards (round limit, time budget) -> Commander writes a low-confidence report, then END
  1. open requests between agents (FIFO)
  2. disputes
  3. claims that need the Skeptic (new or revised)
  4. challenged claims -> their author
  5. reopened claims -> their author
  6. rejected claims not yet considered for appeal -> their author; open appeals -> Commander
  6b. verified incidents changed -> Precursor Analyst (precursor templates for the Forecaster)
  7. replay windows left -> Reality (new log window arrives)
  8. nothing open -> Commander; report ready -> Advisor (plain-language brief) -> human approval
No agent ever hands control to another agent directly: every step returns here.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

from logpulse.cyclic.agents import precursor
from logpulse.cyclic.casefile import (
    APPEALED, CHALLENGED, NEEDS_SKEPTIC, REJECTED, REOPENED, CaseFile,
)

WORKERS = ("sentinel", "investigator", "forecaster")
DISPUTE_STAGE = {"sentinel_rerun": "sentinel", "forecaster_rerun": "forecaster", "arbitrate": "investigator"}
END = "__end__"


def _by_author(case: CaseFile, status: str, extra=lambda c: True) -> Tuple[str, list] | None:
    claims = [c for c in case.claims.values() if c.status == status and extra(c)]
    if not claims:
        return None
    author = claims[0].author
    return author, [c.id for c in claims if c.author == author]


def decide(case: CaseFile) -> Tuple[str, Dict[str, Any], str]:
    if case.done:
        return END, {}, "case closed"

    # 0. stop guards
    if not case.stop_reason:
        if case.round >= case.budget.max_rounds:
            case.stop_reason = f"round limit {case.budget.max_rounds} reached"
        elif case.elapsed() >= case.budget.time_budget_s:
            case.stop_reason = f"time budget {case.budget.time_budget_s:.0f}s reached"
    if case.stop_reason:
        if not case.report_ready:
            return "commander", {"type": "final", "forced": True}, f"stop guard: {case.stop_reason}"
        return END, {}, f"stopped: {case.stop_reason}"

    # 1. open requests between agents
    for r in case.requests:
        if r.status == "open" and r.to in WORKERS:
            return r.to, {"type": "request", "request_id": r.id}, f"open request {r.kind} from {r.sender}"

    # 2. disputes
    for d in case.disputes:
        if d.stage != "resolved":
            return DISPUTE_STAGE[d.stage], {"type": "dispute", "dispute_id": d.id}, f"dispute {d.id} on {d.scope} ({d.stage})"

    # 3. claims for the Skeptic
    pending = [c.id for c in case.claims.values() if c.status in NEEDS_SKEPTIC]
    if pending:
        return "skeptic", {"type": "claims", "ids": pending}, f"{len(pending)} new/revised claim(s) need verification"

    # 4. challenged -> author ; 5. reopened -> author
    for status, why in ((CHALLENGED, "challenged claim(s) go back to their author"), (REOPENED, "reopened claim(s)")):
        hit = _by_author(case, status)
        if hit:
            return hit[0], {"type": "claims", "ids": hit[1]}, f"{len(hit[1])} {why}"

    # 6. appeals
    hit = _by_author(case, REJECTED, lambda c: not c.appeal_considered)
    if hit:
        return hit[0], {"type": "claims", "ids": hit[1]}, f"{len(hit[1])} rejected claim(s): author may appeal once"
    if any(a.status == "open" for a in case.appeals) or any(c.status == APPEALED for c in case.claims.values()):
        return "commander", {"type": "appeals"}, "appeal(s) waiting for the Commander"

    # 6b. precursors: verified incidents changed since the last analysis
    if precursor.due(case):
        return "precursor", {"type": "precursors"}, "verified incidents changed: look for precursor templates"

    # 7. reality: a new log window arrives (replay)
    if case.replay_index < len(case.replay_cutoffs) - 1:
        return "reality", {"type": "replay"}, "nothing open; next replay window arrives"

    # 8. Commander / human
    if not case.report_ready:
        return "commander", {"type": "final"}, "nothing open: Commander reviews and reports"
    if not case.advice_ready:
        return "advisor", {"type": "brief"}, "report ready: Advisor writes the plain-language brief"
    return "human", {"type": "approval"}, "report and brief ready: human approval"
