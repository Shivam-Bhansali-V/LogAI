"""Shared case file for the cyclic multi-agent orchestration.

Every agent reads and writes this one object; the Router reads only its open
items to decide who runs next. Nothing in here calls an agent directly.

Claim lifecycle (enforced by ALLOWED_TRANSITIONS, the Router's decision policy):

    new ──► verified ──► reopened ──► revised ──► verified ...
     │          ▲                       ▲  │
     └► challenged ──► revised ─────────┘  └► challenged / rejected
     └► rejected ──► appealed ──► verified | rejected_final
     awaiting_detail ──► revised (after a Sentinel rescan)
"""

from __future__ import annotations

import time
import uuid
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

# ---------------------------------------------------------------- claim kinds / statuses
ANOMALY = "anomaly"          # Sentinel: "window W on scope S is anomalous"
HYPOTHESIS = "hypothesis"    # Investigator: "service X is the root cause"
FORECAST = "forecast"        # Forecaster: "service X risk is High for the next H minutes"

NEW, CHALLENGED, REVISED, VERIFIED = "new", "challenged", "revised", "verified"
REJECTED, APPEALED, REJECTED_FINAL = "rejected", "appealed", "rejected_final"
REOPENED, AWAITING_DETAIL, SUPERSEDED = "reopened", "awaiting_detail", "superseded"

NEEDS_SKEPTIC = {NEW, REVISED}
TERMINAL = {VERIFIED, REJECTED_FINAL, SUPERSEDED}

ALLOWED_TRANSITIONS: Dict[str, set] = {
    NEW: {VERIFIED, CHALLENGED, REJECTED, AWAITING_DETAIL, SUPERSEDED},
    AWAITING_DETAIL: {REVISED, NEW, SUPERSEDED},
    CHALLENGED: {REVISED, REJECTED, SUPERSEDED},
    REVISED: {VERIFIED, CHALLENGED, REJECTED, AWAITING_DETAIL, SUPERSEDED},
    VERIFIED: {REOPENED, SUPERSEDED},
    REOPENED: {REVISED, REJECTED, AWAITING_DETAIL, SUPERSEDED},
    REJECTED: {APPEALED, REJECTED_FINAL, SUPERSEDED},
    APPEALED: {VERIFIED, REJECTED_FINAL},
    REJECTED_FINAL: set(),
    SUPERSEDED: set(),
}

# ---------------------------------------------------------------- request kinds
REQ_SCAN = "scan"                      # -> Sentinel: first scan of the visible log
REQ_RESCAN = "rescan"                  # -> Sentinel: finer window / other service (back edge 2)
REQ_INVESTIGATE = "investigate"        # -> Investigator: build a root-cause hypothesis
REQ_REBUILD = "rebuild"                # -> Investigator: rebuild after a rescan (back edge 2)
REQ_FORECAST = "forecast"              # -> Forecaster: per-service risk forecast
REQ_TEST_PREDICTION = "test_prediction"  # -> Forecaster: falsify a hypothesis (back edge 3)
REQ_SCORE = "score_predictions"        # -> Forecaster: score past forecasts vs reality (back edge 8)
REQ_RECALIBRATE = "recalibrate"        # -> Forecaster: overconfident, shrink (back edge 8)
REQ_REEVALUATE = "reevaluate"          # -> Investigator: re-check a verified hypothesis on new data
REQ_ALTERNATIVE = "alternative"        # -> Investigator: human rejected the action (back edge 7)


def short_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:6]}"


class Check(BaseModel):
    name: str
    ok: bool
    detail: str = ""


class Claim(BaseModel):
    id: str
    kind: Literal["anomaly", "hypothesis", "forecast"]
    author: Literal["sentinel", "investigator", "forecaster"]
    status: str = NEW
    version: int = 1
    statement: str = ""
    scope: str = "system"              # service / component the claim is about
    window_start: str = ""
    window_end: str = ""
    confidence: float = 0.5
    evidence_line_ids: List[int] = Field(default_factory=list)
    data: Dict[str, Any] = Field(default_factory=dict)   # kind-specific payload
    checks: List[Check] = Field(default_factory=list)    # latest Skeptic checks
    challenges: List[str] = Field(default_factory=list)  # open issues the author must address
    history: List[Dict[str, Any]] = Field(default_factory=list)
    revisions: int = 0
    reopens: int = 0
    appeal_used: bool = False
    appeal_considered: bool = False
    params: Dict[str, Any] = Field(default_factory=dict)  # parameters that produced this claim


class Request(BaseModel):
    id: str
    kind: str
    sender: str
    to: Literal["sentinel", "investigator", "forecaster", "skeptic", "commander", "precursor", "advisor"]
    claim_id: str = ""
    payload: Dict[str, Any] = Field(default_factory=dict)
    status: Literal["open", "done", "dropped"] = "open"
    result: str = ""


class Dispute(BaseModel):
    """Sentinel and Forecaster disagree about the same service/time (back edge 4)."""

    id: str
    anomaly_claim: str
    forecast_claim: str
    scope: str
    window: str
    stage: Literal["sentinel_rerun", "forecaster_rerun", "arbitrate", "resolved"] = "sentinel_rerun"
    notes: List[str] = Field(default_factory=list)
    outcome: str = ""


class Appeal(BaseModel):
    id: str
    claim_id: str
    author: str
    new_evidence: List[int] = Field(default_factory=list)
    argument: str = ""
    status: Literal["open", "granted", "denied"] = "open"
    decision_note: str = ""


class GuardrailEvent(BaseModel):
    agent: str
    guardrail: str
    passed: bool
    detail: str = ""
    claim_id: str = ""


class StepTrace(BaseModel):
    step: int
    agent: str
    action: str
    reason: str
    seconds: float = 0.0
    detail: Dict[str, Any] = Field(default_factory=dict)


class Budget(BaseModel):
    max_rounds: int = 80
    max_revisions_per_claim: int = 3
    max_reopens_per_claim: int = 2
    max_self_corrections: int = 2
    time_budget_s: float = 420.0
    confidence_threshold: float = 0.55
    started_at: float = Field(default_factory=time.time)


class CaseFile(BaseModel):
    run_id: str
    dataset_id: str
    raw_path: str
    processed_dir: str
    # replay ("reality" back edge 8): agents only see records with timestamp <= visible_until
    replay_cutoffs: List[str] = Field(default_factory=list)
    replay_index: int = 0
    visible_until: str = ""
    window_minutes: int = 1

    ingest: Dict[str, Any] = Field(default_factory=dict)
    integrity: Dict[str, Any] = Field(default_factory=dict)

    claims: Dict[str, Claim] = Field(default_factory=dict)
    requests: List[Request] = Field(default_factory=list)
    disputes: List[Dispute] = Field(default_factory=list)
    appeals: List[Appeal] = Field(default_factory=list)

    forecaster_calibration: float = 1.0      # multiplicative shrink after overconfidence
    forecast_scores: List[Dict[str, Any]] = Field(default_factory=list)
    memory_matches: List[Dict[str, Any]] = Field(default_factory=list)
    precursors: List[Dict[str, Any]] = Field(default_factory=list)   # Precursor Analyst: significant precursor templates
    precursor_basis: str = ""
    advice: Dict[str, Any] = Field(default_factory=dict)             # Advisor: verified plain-language brief
    advice_ready: bool = False

    guardrails: List[GuardrailEvent] = Field(default_factory=list)
    trace: List[StepTrace] = Field(default_factory=list)
    self_corrections: List[Dict[str, Any]] = Field(default_factory=list)
    llm_calls: int = 0
    llm_errors: List[str] = Field(default_factory=list)

    budget: Budget = Field(default_factory=Budget)
    round: int = 0
    next_agent: str = ""
    next_reason: str = ""
    focus: Dict[str, Any] = Field(default_factory=dict)  # the item the Router handed over
    stop_reason: str = ""
    low_confidence: bool = False

    report: Dict[str, Any] = Field(default_factory=dict)
    report_ready: bool = False
    human_decisions: List[Dict[str, Any]] = Field(default_factory=list)
    human_rejections: int = 0
    rejected_services: List[str] = Field(default_factory=list)   # operator rejected (permanent)
    ruled_out_services: List[str] = Field(default_factory=list)  # contradicted on the current data (reset by new windows)
    done: bool = False

    # ------------------------------------------------------------ helpers
    def add_claim(self, claim: Claim) -> Claim:
        claim.history.append({"round": self.round, "event": "created", "status": claim.status, "by": claim.author})
        self.claims[claim.id] = claim
        return claim

    def set_status(self, claim_id: str, new_status: str, by: str, note: str = "") -> bool:
        """Router decision policy: refuse transitions outside ALLOWED_TRANSITIONS."""
        c = self.claims[claim_id]
        ok = new_status in ALLOWED_TRANSITIONS.get(c.status, set())
        self.guardrails.append(GuardrailEvent(
            agent="router", guardrail="decision_policy", passed=ok, claim_id=claim_id,
            detail=f"{c.status} -> {new_status} by {by}" + ("" if ok else " (blocked)"),
        ))
        if not ok:
            return False
        c.history.append({"round": self.round, "event": f"{c.status}->{new_status}", "by": by, "note": note[:300]})
        c.status = new_status
        return True

    def open_requests(self, to: Optional[str] = None) -> List[Request]:
        return [r for r in self.requests if r.status == "open" and (to is None or r.to == to)]

    def post(self, kind: str, sender: str, to: str, claim_id: str = "", **payload: Any) -> Optional[Request]:
        for r in self.open_requests(to):  # no duplicate open requests
            if r.kind == kind and r.claim_id == claim_id:
                return None
        req = Request(id=short_id("REQ"), kind=kind, sender=sender, to=to, claim_id=claim_id, payload=payload)
        self.requests.append(req)
        return req

    def by_kind(self, kind: str, statuses: Optional[set] = None) -> List[Claim]:
        return [c for c in self.claims.values() if c.kind == kind and (statuses is None or c.status in statuses)]

    def guard(self, agent: str, name: str, passed: bool, detail: str = "", claim_id: str = "") -> bool:
        self.guardrails.append(GuardrailEvent(agent=agent, guardrail=name, passed=passed, detail=detail[:400], claim_id=claim_id))
        return passed

    def elapsed(self) -> float:
        return time.time() - self.budget.started_at
