"""LangGraph wiring of the cyclic, self-correcting orchestration.

    START -> ingest -> router <-> {sentinel, investigator, forecaster, skeptic, reality}
                       router -> commander -> router
                       router -> human (interrupt) -> router | END

Every agent edge returns to the router, which makes the flow a cycle. The human
gate uses LangGraph's interrupt(): the run pauses, the operator approves or
rejects, and the run resumes from the checkpoint.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, TypedDict

import pandas as pd
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from logpulse import state as S
from logpulse.agents.ingestion_agent import run_ingestion_agent
from logpulse.config import PROJECT_ROOT, load_config
from logpulse.cyclic import guardrails as G
from logpulse.cyclic import router as R
from logpulse.cyclic.agents import advisor, commander, forecaster, investigator, memory, precursor, sentinel, skeptic
from logpulse.cyclic.casefile import (
    HYPOTHESIS, REOPENED, REQ_ALTERNATIVE, REQ_REEVALUATE, REQ_SCAN, REQ_SCORE, VERIFIED, Budget, CaseFile, StepTrace,
)
from logpulse.cyclic.context import RunContext, clear_cache
from logpulse.detection.signals import build_signals
from logpulse.logger import get_logger
from logpulse.runmeta import window_minutes

log = get_logger("cyclic")


class GraphState(TypedDict):
    case: Dict[str, Any]


def _load(state: GraphState) -> CaseFile:
    return CaseFile.model_validate(state["case"])


def _save(case: CaseFile) -> Dict[str, Any]:
    return {"case": case.model_dump(mode="json")}


# ---------------------------------------------------------------- non-agent nodes
def node_ingest(state: GraphState) -> Dict[str, Any]:
    case = _load(state)
    t0 = time.time()
    cfg = load_config(dataset_id=case.dataset_id, raw_path=case.raw_path, processed_dir=case.processed_dir)
    res = run_ingestion_agent(cfg)
    sig = build_signals(cfg)
    case.window_minutes = window_minutes(cfg)
    clear_cache()
    parsed = pd.read_parquet(cfg["paths"]["parsed"], columns=[S.COL_TIMESTAMP])
    t_min, t_max = parsed[S.COL_TIMESTAMP].min(), parsed[S.COL_TIMESTAMP].max()
    fractions = case.ingest.get("replay_fractions") or [1.0]
    case.replay_cutoffs = [str(t_max if f >= 1.0 else (t_min + (t_max - t_min) * f).floor(f"{case.window_minutes}min")) for f in fractions]
    case.replay_index = 0
    case.visible_until = case.replay_cutoffs[0]
    case.ingest.update({
        "lines": res["reader"]["rows_parsed"], "lines_bad": res["reader"]["lines_bad"], "adapter": res["reader"]["adapter"],
        "templates": res["templates"]["templates_found"], "events": res["merge"]["events_after"],
        "windows": res["features"]["windows"], "window_minutes": case.window_minutes, "signals": sig.get("by_signal", {}),
        "first_timestamp": str(t_min), "last_timestamp": str(t_max), "seconds": round(time.time() - t0, 2),
    })
    G.integrity_snapshot(case)
    case.post(REQ_SCAN, "ingest", "sentinel", since="")
    case.trace.append(StepTrace(step=0, agent="ingest", action=f"parsed {case.ingest['lines']} records, {case.ingest['events']} events, "
                                f"{case.ingest['windows']} windows; visible until {case.visible_until}", reason="start",
                                seconds=case.ingest["seconds"]))
    return _save(case)


def node_reality(case: CaseFile, focus: Dict[str, Any]) -> str:
    """Back edge 8: a new log window arrives; past forecasts get scored, open claims re-evaluated."""
    prev = case.visible_until
    case.replay_index += 1
    case.visible_until = case.replay_cutoffs[case.replay_index]
    case.post(REQ_SCORE, "reality", "forecaster")
    case.post(REQ_SCAN, "reality", "sentinel", since=prev)
    for h in case.by_kind(HYPOTHESIS, {VERIFIED}):
        case.post(REQ_REEVALUATE, "reality", "investigator", h.id)
    case.report_ready = False
    case.ruled_out_services = []  # new evidence: earlier contradictions no longer bind
    return f"new log window: visible {prev} -> {case.visible_until}"


AGENTS: Dict[str, Callable[[CaseFile, Dict[str, Any]], str]] = {
    "sentinel": sentinel.run, "investigator": investigator.run, "forecaster": forecaster.run,
    "skeptic": skeptic.run, "commander": commander.run, "reality": node_reality,
    "precursor": precursor.run, "advisor": advisor.run,
}


def _agent_node(name: str, progress: Optional[Callable[[str], None]], step_cb: Optional[Callable[[dict], None]] = None):
    fn = AGENTS[name]

    def node(state: GraphState) -> Dict[str, Any]:
        case = _load(state)
        case.round += 1
        t0 = time.time()
        try:
            action = fn(case, case.focus)
        except Exception as exc:  # an agent failure must not kill the loop; the Router sees the state as it was
            log.exception(f"{name} failed")
            action = f"ERROR {type(exc).__name__}: {exc}"
            for r in case.requests:
                if r.id == case.focus.get("request_id"):
                    r.status, r.result = "dropped", action
            if case.focus.get("type") == "dispute":
                for d in case.disputes:
                    if d.id == case.focus.get("dispute_id"):
                        d.stage, d.outcome = "resolved", action
            if case.focus.get("type") == "claims":
                for cid in case.focus.get("ids", []):
                    c = case.claims[cid]
                    c.appeal_considered = True
                    if c.status in ("new", "revised", "challenged", "reopened"):
                        c.status = "rejected_final"
        step = StepTrace(step=case.round, agent=name, action=str(action)[:600], reason=case.next_reason,
                         seconds=round(time.time() - t0, 2), detail={"focus": case.focus})
        case.trace.append(step)
        if progress:
            progress(f"[{case.round:>3}] {name:<12} <- {case.next_reason}\n      {str(action)[:220]}")
        if step_cb:
            step_cb({**step.model_dump(mode="json"), "open_claims": sum(c.status not in ("verified", "rejected_final", "superseded")
                                                                          for c in case.claims.values()),
                     "visible_until": case.visible_until, "elapsed": round(case.elapsed(), 1), "llm_calls": case.llm_calls})
        return _save(case)

    return node


def node_router(state: GraphState) -> Dict[str, Any]:
    case = _load(state)
    agent, focus, reason = R.decide(case)
    case.next_agent, case.focus, case.next_reason = agent, focus, reason
    return _save(case)


def node_human(state: GraphState) -> Dict[str, Any]:
    case = _load(state)
    rep = case.report
    decision = interrupt({
        "run_id": case.run_id, "root_cause": (rep.get("root_cause") or {}).get("service"),
        "confidence": rep.get("overall_confidence"), "summary": rep.get("executive_summary", "")[:1200],
        "recommendations": [f"{r['title']} -> {r['target']}" for r in rep.get("recommendations", [])],
        "rejections_so_far": case.human_rejections,
        "plain": case.advice.get("sections", []), "risk_level": case.advice.get("risk_level"),
        "threshold": case.budget.confidence_threshold, "integrity_ok": rep.get("integrity_ok", True),
        "unsupported": (rep.get("report_validation") or {}).get("unsupported", 0),
        "brief_verified": case.advice.get("verified") if case.advice else None,
    })
    decision = decision if isinstance(decision, dict) else {"decision": str(decision)}
    verdict = str(decision.get("decision", "approve")).lower()
    note = str(decision.get("note", ""))[:400]
    by = "commander" if decision.get("by") == "commander" else "operator"
    case.round += 1
    case.human_decisions.append({"round": case.round, "decision": verdict, "note": note, "by": by,
                                 "root_cause": (rep.get("root_cause") or {}).get("service")})
    hyp = next((h for h in case.by_kind(HYPOTHESIS, {VERIFIED})), None)
    if verdict.startswith("rej") and hyp is not None and case.human_rejections < 2:
        # back edge 7: the operator's note reopens the root-cause claim; Investigator must propose an alternative
        case.human_rejections += 1
        case.rejected_services = list(dict.fromkeys(case.rejected_services + [hyp.scope]))
        hyp.data["reopen_reason"] = f"{by} rejected the action at the gate: {note}"
        case.set_status(hyp.id, REOPENED, "human", note or f"{by} rejected the recommended action")
        case.post(REQ_ALTERNATIVE, "human", "investigator", hyp.id, note=note)
        case.report_ready = False
        action = f"{by} REJECTED ({note}); root cause {hyp.scope} reopened"
    else:
        case.done = True
        approved = not verdict.startswith("rej")
        if hyp is not None:
            memory.remember(case, hyp.scope, hyp.data.get("templates", []), approved, hyp.confidence)
        action = f"{by} {'APPROVED' if approved else 'rejected (no further alternative)'}" + (f": {note}" if note else "")
    case.trace.append(StepTrace(step=case.round, agent="human", action=action, reason=case.next_reason))
    return _save(case)


def _route(state: GraphState) -> str:
    nxt = state["case"]["next_agent"]
    return END if nxt == R.END else nxt


def build_graph(progress: Optional[Callable[[str], None]] = None, checkpointer=None,
                step_cb: Optional[Callable[[dict], None]] = None):
    g = StateGraph(GraphState)
    g.add_node("ingest", node_ingest)
    g.add_node("router", node_router)
    for name in AGENTS:
        g.add_node(name, _agent_node(name, progress, step_cb))
    g.add_node("human", node_human)
    g.add_edge(START, "ingest")
    g.add_edge("ingest", "router")
    g.add_conditional_edges("router", _route, {**{n: n for n in AGENTS}, "human": "human", END: END})
    for name in AGENTS:
        g.add_edge(name, "router")
    g.add_edge("human", "router")
    return g.compile(checkpointer=checkpointer or MemorySaver())


def export_mermaid() -> str:
    return build_graph().get_graph().draw_mermaid()


# ---------------------------------------------------------------- runner
def run_case(
    dataset_id: str = "openstack_abnormal",
    raw_path: str = "",
    replay: List[float] | None = None,
    human: str = "reject-once",
    budget: Budget | None = None,
    out_dir: str | Path | None = None,
    progress: Optional[Callable[[str], None]] = print,
    human_fn: Optional[Callable[[dict], dict]] = None,
    step_cb: Optional[Callable[[dict], None]] = None,
    run_id: str = "",
) -> CaseFile:
    """human: 'approve' | 'reject-once' (simulated operator rejects the first action) | 'interactive' (stdin)
    | 'commander' (the Commander decides at the gate by a fixed policy, see commander.gate_decision)."""
    cfg0 = load_config(dataset_id=dataset_id, raw_path=raw_path or None)
    raw = str(cfg0["paths"]["raw_log"])
    run_id = run_id or f"{dataset_id}-{time.strftime('%Y%m%d-%H%M%S')}"
    out = Path(out_dir) if out_dir else PROJECT_ROOT / "output" / "cyclic" / run_id
    out.mkdir(parents=True, exist_ok=True)
    case = CaseFile(run_id=run_id, dataset_id=dataset_id, raw_path=raw, processed_dir=str(out.resolve()),
                    budget=budget or Budget())
    case.ingest["replay_fractions"] = replay or [0.6, 0.8, 1.0]
    app = build_graph(progress=progress, step_cb=step_cb)
    config = {"configurable": {"thread_id": run_id}, "recursion_limit": 10_000}

    def decide(payload: dict) -> dict:
        if human_fn:
            return human_fn(payload)
        if human == "commander":
            from logpulse.cyclic.agents.commander import gate_decision

            return gate_decision(payload)
        if human == "interactive":
            print("\n=== HUMAN APPROVAL ===\n" + json.dumps(payload, indent=2))
            ans = input("approve / reject? ").strip().lower() or "approve"
            note = input("note: ").strip() if ans.startswith("rej") else ""
            return {"decision": ans, "note": note}
        if human == "reject-once" and payload.get("rejections_so_far", 0) == 0:
            return {"decision": "reject", "note": f"Restarting {payload.get('root_cause')} did not help in staging; find another cause"}
        return {"decision": "approve", "note": "approved by operator policy"}

    result = app.invoke({"case": case.model_dump(mode="json")}, config)
    while "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        if step_cb:
            step_cb({"step": -1, "agent": "human", "action": "approval requested", "reason": "report ready", "detail": payload})
        if progress:
            progress(f"[human] approval requested: root cause {payload.get('root_cause')} (confidence {payload.get('confidence')})")
        result = app.invoke(Command(resume=decide(payload)), config)
    final = CaseFile.model_validate(result["case"])

    from logpulse.cyclic.report import write_outputs  # local import: report reads the finished case

    write_outputs(final, out, app)
    return final
