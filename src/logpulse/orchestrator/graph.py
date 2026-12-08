"""LangGraph StateGraph: ingest -> doctor -> skeptic -> correlate -> predict -> advise -> verify."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from langgraph.graph import END, START, StateGraph

from logpulse.agents.advisor_agent import run_advisor_agent
from logpulse.agents.verify_bridge import verify
from logpulse.agents.correlation_agent import run_correlation_agent
from logpulse.agents.ingestion_agent import run_ingestion_agent
from logpulse.agents.prediction_agent import run_prediction_agent
from logpulse.config import load_config
from logpulse.correlation.evidence_store import EvidenceStore
from logpulse.detection.doctor import run_doctor
from logpulse.detection.findings import run_findings
from logpulse.detection.skeptic import run_skeptic
from logpulse.logger import get_logger
from logpulse.state import AgentStepTrace, LogPulseState

log = get_logger("orchestrator")


def _cfg_from_state(state: LogPulseState) -> dict:
    raw = state.raw_path or None
    cfg = load_config(
        dataset_id=state.dataset_id,
        raw_path=raw,
        use_dataset_cache=state.use_cache,
        processed_dir=state.processed_dir or None,
    )
    return cfg


def build_graph(progress_cb: Optional[Callable[[str], None]] = None):
    """Compile the 5-agent LangGraph StateGraph."""

    def _notify(stage: str):
        if progress_cb:
            progress_cb(stage)

    def node_ingest(state: LogPulseState) -> Dict[str, Any]:
        _notify("ingest")
        t0 = time.time()
        cfg = _cfg_from_state(state)
        res = run_ingestion_agent(cfg, adapter_override=None if state.adapter_name == "auto" else state.adapter_name)
        elapsed = round(time.time() - t0, 2)
        r, t, m, e, f = res["reader"], res["templates"], res["merge"], res["eda"], res["features"]

        trace = list(state.agent_trace) + [
            AgentStepTrace(
                agent="Agent 1: Ingestion & Parsing",
                seconds=elapsed,
                summary={**r, "templates": t["templates_found"], "events": m["events_after"], "windows": f["windows"]},
            )
        ]
        return {
            "adapter_name": r["adapter"],
            "window_minutes": f["window_minutes"],
            "ingestion_summary": {**r, "templates": t["templates_found"], "events": m["events_after"], "windows": f["windows"]},
            "eda_summary": e,
            "agent_trace": trace,
        }

    def node_doctor(state: LogPulseState) -> Dict[str, Any]:
        _notify("doctor")
        t0 = time.time()
        d = run_doctor(_cfg_from_state(state))
        trace = list(state.agent_trace) + [
            AgentStepTrace(agent="Agent 2a: Doctor (signals)", seconds=round(time.time() - t0, 2), summary=d)
        ]
        return {"anomaly_summary": d, "agent_trace": trace}

    def node_skeptic(state: LogPulseState) -> Dict[str, Any]:
        _notify("skeptic")
        t0 = time.time()
        cfg = _cfg_from_state(state)
        s = run_skeptic(cfg)
        run_findings(cfg)
        trace = list(state.agent_trace) + [
            AgentStepTrace(agent="Agent 2b: Skeptic", seconds=round(time.time() - t0, 2), summary=s)
        ]
        return {
            "anomaly_summary": {**state.anomaly_summary, **s},
            "confirmed_count": s["confirmed"],
            "downgraded_count": s["downgraded"],
            "rejected_count": s["rejected"],
            "has_anomalies": (s["confirmed"] + s["downgraded"]) > 0,
            "agent_trace": trace,
        }

    def node_correlate(state: LogPulseState) -> Dict[str, Any]:
        _notify("correlate")
        t0 = time.time()
        cfg = _cfg_from_state(state)
        c = run_correlation_agent(cfg)
        store = EvidenceStore(cfg)
        corr = store.load_json("correlation", {})
        elapsed = round(time.time() - t0, 2)

        trace = list(state.agent_trace) + [
            AgentStepTrace(agent="Agent 3: Correlation & RCA", seconds=elapsed, summary=c)
        ]
        return {
            "correlation_summary": c,
            "root_causes": corr.get("root_causes", [])[:5],
            "agent_trace": trace,
        }

    def node_predict(state: LogPulseState) -> Dict[str, Any]:
        _notify("predict")
        t0 = time.time()
        cfg = _cfg_from_state(state)
        p = run_prediction_agent(cfg)
        elapsed = round(time.time() - t0, 2)

        risk_level = p.get("overall_risk_level", "Low")
        trace = list(state.agent_trace) + [
            AgentStepTrace(agent="Agent 4: Failure Prediction", seconds=elapsed, summary=p)
        ]
        return {
            "prediction_summary": p,
            "risk_level": risk_level,
            "risk_score": float(p.get("overall_risk_score", 0.0)),
            "urgent_flag": risk_level == "High",
            "agent_trace": trace,
        }

    def node_advise(state: LogPulseState) -> Dict[str, Any]:
        _notify("advise")
        t0 = time.time()
        cfg = _cfg_from_state(state)
        a = run_advisor_agent(cfg, urgent=state.urgent_flag, use_llm_brief=False)
        store = EvidenceStore(cfg)
        recs_doc = store.load_json("recommendations", {})
        elapsed = round(time.time() - t0, 2)

        trace = list(state.agent_trace) + [
            AgentStepTrace(agent="Agent 5: Preventive Advisor", seconds=elapsed, summary=a)
        ]
        return {
            "recommendations": recs_doc.get("recommendations", []),
            "advisor_summary": recs_doc.get("executive_summary", ""),
            "agent_trace": trace,
        }

    def node_verify(state: LogPulseState) -> Dict[str, Any]:
        _notify("verify")
        t0 = time.time()
        cfg = _cfg_from_state(state)
        store = EvidenceStore(cfg)
        sources = {k: store.load_json(k, {}) for k in ("findings", "correlation", "prediction", "precursors")}
        recs = store.load_json("recommendations", {})
        text = " ".join([recs.get("executive_summary", "")] + [f"{r['title']}." for r in recs.get("recommendations", [])])
        res = verify(text, [{"tool": f"read_{k}", "args": {}, "output": v} for k, v in sources.items()], cfg)
        summary = {"dropped": res.get("dropped", 0), "claims": len(res.get("claims", [])),
                   "confidence_after": res.get("confidence_after")}
        trace = list(state.agent_trace) + [
            AgentStepTrace(agent="Verifier", seconds=round(time.time() - t0, 2), summary=summary)
        ]
        return {"validation_summary": summary, "agent_trace": trace}

    builder = StateGraph(LogPulseState)
    builder.add_node("ingest", node_ingest)
    builder.add_node("doctor", node_doctor)
    builder.add_node("skeptic", node_skeptic)
    builder.add_node("correlate", node_correlate)
    builder.add_node("predict", node_predict)
    builder.add_node("advise", node_advise)
    builder.add_node("verify", node_verify)

    builder.add_edge(START, "ingest")
    builder.add_edge("ingest", "doctor")
    builder.add_edge("doctor", "skeptic")
    builder.add_conditional_edges(
        "skeptic",
        route_after_anomaly,
        {"correlate": "correlate", "advise": "advise"},
    )
    builder.add_edge("correlate", "predict")
    builder.add_conditional_edges(
        "predict",
        route_after_predict,
        {"advise": "advise"},
    )
    builder.add_edge("advise", "verify")
    builder.add_edge("verify", END)
    return builder.compile()


def route_after_anomaly(state: LogPulseState) -> str:
    return "correlate" if state.has_anomalies else "advise"


def route_after_predict(state: LogPulseState) -> str:
    return "advise"


def export_mermaid() -> str:
    return build_graph().get_graph().draw_mermaid()


def run_pipeline(
    dataset_id: str = "bgl_2k",
    raw_path: str = "",
    adapter_name: str = "auto",
    save_to_cache: bool = True,
    progress_cb: Optional[Callable[[str], None]] = None,
    processed_dir: str | Path | None = None,
) -> LogPulseState:
    """Run all agents on one dataset or file.

    processed_dir: write every artifact into this run folder (headless runner / Docker).
    """
    cfg = load_config(
        dataset_id=dataset_id,
        raw_path=raw_path or None,
        use_dataset_cache=False,
        processed_dir=processed_dir,
    )
    init_state = LogPulseState(
        dataset_id=dataset_id,
        raw_path=str(cfg["paths"]["raw_log"]),
        adapter_name=adapter_name,
        use_cache=False,
        processed_dir=str(processed_dir or ""),
    )
    app = build_graph(progress_cb=progress_cb)
    final_dict = app.invoke(init_state)
    final_state = LogPulseState(**final_dict)

    with open(cfg["paths"]["orchestrator_state"], "w", encoding="utf-8") as f:
        json.dump(final_state.model_dump(), f, indent=2)

    if save_to_cache and processed_dir is None:
        cache_dir = Path(cfg["paths"]["cache_dir"]) / dataset_id
        cache_dir.mkdir(parents=True, exist_ok=True)
        proc_dir = Path(cfg["paths"]["processed_dir"])
        for item in proc_dir.iterdir():
            if item.is_file() and item.suffix in (".json", ".parquet", ".bin"):
                shutil.copy2(item, cache_dir / item.name)

    return final_state


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run LogPulse 5-agent LangGraph pipeline")
    parser.add_argument("--dataset", default="bgl_2k")
    parser.add_argument("--raw-path", default="")
    parser.add_argument("--adapter", default="auto")
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()

    res = run_pipeline(
        dataset_id=args.dataset,
        raw_path=args.raw_path,
        adapter_name=args.adapter,
        save_to_cache=not args.no_cache,
    )
    log.info(
        f"Finished | dataset={res.dataset_id} | anomalies={res.confirmed_count}C/{res.downgraded_count}D | "
        f"risk={res.risk_level} ({res.risk_score})"
    )
