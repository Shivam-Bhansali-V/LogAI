"""Agent 5: Preventive Advisor — playbooks with cited line ids, tool-calling QA, Verifier on every answer.

Works fully without an LLM: playbooks are rule-based and questions get a
deterministic answer built from the same read-only tools the LLM would call.
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Any, Dict, List

from logpulse.agents.verify_bridge import verify
from logpulse.config import load_config, load_dependencies_config
from logpulse.correlation.evidence_store import EvidenceStore
from logpulse.llm.client import LLMClient
from logpulse.logger import get_logger
from logpulse.tools.advisor_tools import TOOL_SCHEMAS, build_tool_executor

log = get_logger("advisor")

SYSTEM_PROMPT = """You are LogAI Advisor, a senior SRE reading the results of an automated log analysis.
Use the tools. Ground every statement in tool outputs and cite log records as L<line_id>.
Never invent line ids, numbers, services or timestamps: a plain-code Verifier drops any sentence
it cannot back up. The risk score is a score, not a probability. If evidence is thin, say so.
Answer in three short parts: what is happening (with cited lines), likely root cause and risk,
and what to do next.
"""


def _cited_lines(top_findings: List[dict], root_causes: List[dict], limit: int = 6) -> List[int]:
    ids: List[int] = []
    for src in [f.get("evidence_line_ids", []) for f in top_findings[:3]] + [rc.get("evidence_line_ids", []) for rc in root_causes[:1]]:
        for i in src:
            if int(i) not in ids:
                ids.append(int(i))
    return ids[:limit]


def select_playbooks(cfg: dict, urgent: bool = False) -> Dict[str, Any]:
    store = EvidenceStore(cfg)
    playbooks = load_dependencies_config().get("playbooks", [])

    findings = store.load_json("findings", {})
    corr = store.load_json("correlation", {})
    pred = store.load_json("prediction", {})

    top_findings = findings.get("top_findings", [])
    root_causes = corr.get("root_causes", [])
    risk_level = pred.get("overall_risk_level", "Low")
    risk_score = float(pred.get("overall_risk_score", 0.0))
    line_ids = _cited_lines(top_findings, root_causes)

    if not top_findings and risk_level == "Low":
        pb = next((p for p in playbooks if p["id"] == "PB-05"), {})
        recs = [{
            "playbook_id": pb.get("id", "PB-05"),
            "title": pb.get("name", "Routine Monitoring"),
            "action": pb.get("action", "Continue automated baseline monitoring."),
            "expected_impact": pb.get("expected_impact", "Maintains baseline SLOs."),
            "confidence": 0.9,
            "priority": "Low",
            "cited_evidence": ["No confirmed anomaly episode in this log."],
            "cited_line_ids": [],
        }]
        summary = "No confirmed anomaly and a Low risk score. Routine monitoring is enough."
        payload = {"urgent": False, "risk_level": "Low", "risk_score": risk_score, "recommendations": recs, "executive_summary": summary}
        with open(cfg["paths"]["recommendations"], "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        return payload

    corpus = " ".join(
        [f.get("type", "") + " " + " ".join(f.get("detectors", [])) for f in top_findings[:5]]
        + [r for f in top_findings[:5] for r in f.get("reasons", [])]
        + [rc.get("top_template", "") + " " + rc.get("service", "") for rc in root_causes[:3]]
        + (["downstream"] if any(rc.get("downstream_services") for rc in root_causes[:1]) else [])
    ).lower()

    citations = [f"{f['type'] or 'anomaly'} at {f['peak_window']} on {f['scope']} (score {f['score']})" for f in top_findings[:3]]
    if root_causes:
        rc0 = root_causes[0]
        citations.append(f"Root cause candidate {rc0['service']}, first trouble at {rc0['earliest_onset']}")

    recs: List[Dict[str, Any]] = []
    for pb in playbooks:
        if pb["id"] == "PB-05":
            continue
        hits = sum(1 for t in pb.get("triggers", []) if t in corpus)
        if hits > 0 or (urgent and pb["id"] in ("PB-01", "PB-02")):
            recs.append({
                "playbook_id": pb["id"],
                "title": pb["name"],
                "action": pb["action"],
                "expected_impact": pb["expected_impact"],
                "confidence": round(min(0.95, float(pb.get("base_confidence", 0.75)) + 0.03 * hits), 2),
                "priority": "High" if (urgent or risk_level == "High") else "Medium",
                "cited_evidence": citations[:3],
                "cited_line_ids": line_ids,
                "_hits": hits,
            })
    recs.sort(key=lambda r: -r.pop("_hits"))

    if not recs and playbooks:
        pb0 = playbooks[0]
        recs.append({
            "playbook_id": pb0["id"], "title": pb0["name"], "action": pb0["action"],
            "expected_impact": pb0["expected_impact"], "confidence": pb0.get("base_confidence", 0.78),
            "priority": risk_level, "cited_evidence": citations[:2] or ["Elevated anomaly signal."], "cited_line_ids": line_ids,
        })

    top_rc = root_causes[0]["service"] if root_causes else "system-wide"
    ttf = pred.get("time_to_failure", {})
    ttf_txt = f" Estimated time to failure: {ttf['estimated_minutes']} min." if ttf.get("estimated_minutes") is not None else ""
    cite_txt = f" Evidence: {', '.join(f'L{i}' for i in line_ids[:4])}." if line_ids else ""
    exec_summary = (
        f"Risk is {risk_level} (score {risk_score:.2f}). Most likely root cause: {top_rc}. "
        f"{len(top_findings)} verified anomaly episode(s).{ttf_txt}{cite_txt}"
    )
    payload = {
        "urgent": bool(urgent or risk_level == "High"),
        "risk_level": risk_level,
        "risk_score": risk_score,
        "recommendations": recs[:4],
        "executive_summary": exec_summary,
    }
    with open(cfg["paths"]["recommendations"], "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload


def _deterministic_answer(question: str, cfg: dict) -> tuple[str, List[Dict[str, Any]]]:
    """Answer from the same tools the LLM would use; returns (answer, tool_calls)."""
    execute = build_tool_executor(cfg)
    calls: List[Dict[str, Any]] = []

    def call(name: str, **args: Any) -> Any:
        out = execute(name, args)
        calls.append({"tool": name, "args": args, "output": out})
        return out

    anomalies = call("get_anomalies", limit=3)
    rca = call("get_root_cause")
    pred = call("get_prediction")
    recs = EvidenceStore(cfg).load_json("recommendations", {})
    calls.append({"tool": "read_recommendations", "args": {}, "output": recs})  # playbook text is quoted as is

    top = anomalies.get("anomalies", [])
    parts = [f"Risk is {pred.get('overall_risk_level', 'Low')} with a score of {pred.get('overall_risk_score', 0.0)}. "
             f"There are {len(top)} verified anomaly episode(s)."]
    if top:
        f0 = top[0]
        lines = ", ".join(f"L{i}" for i in f0.get("evidence_line_ids", [])[:3])
        parts.append(f"The strongest episode peaks at {f0['peak_window']} on {f0['scope']}: {f0['reasons'][0] if f0['reasons'] else f0.get('type', '')}"
                     + (f" (see {lines})." if lines else "."))
    rcs = rca.get("root_causes", [])
    if rcs:
        rc0 = rcs[0]
        lines = ", ".join(f"L{i}" for i in rc0.get("evidence_line_ids", [])[:3])
        parts.append(f"Most likely root cause: {rc0['service']} (score {rc0['root_cause_score']}), first trouble at {rc0['earliest_onset']}"
                     + (f", see {lines}." if lines else "."))
    ttf = pred.get("time_to_failure", {})
    if ttf.get("estimated_minutes") is not None:
        parts.append(f"Time to failure is about {ttf['estimated_minutes']} min (band {ttf['band_low_minutes']} to {ttf['band_high_minutes']} min).")
    for r in recs.get("recommendations", [])[:2]:
        parts.append(f"Next step ({r['priority']}): {r['title']}. {r['action']}")
    return "\n".join(parts), calls


def answer_question(question: str, cfg: dict | None = None) -> Dict[str, Any]:
    cfg = cfg or load_config()
    llm_res = LLMClient().chat_with_tools(
        system_prompt=SYSTEM_PROMPT,
        user_prompt=question,
        tools=TOOL_SCHEMAS,
        tool_executor=build_tool_executor(cfg),
        max_rounds=5,
    )

    if llm_res.get("ok") and llm_res.get("content"):
        answer, calls = llm_res["content"], llm_res.get("tool_calls", [])
        res = {"provider": llm_res["provider"], "model": llm_res.get("model", ""), "fallback_used": False}
    else:
        answer, calls = _deterministic_answer(question, cfg)
        res = {"provider": "rule_fallback", "model": "deterministic", "fallback_used": True,
               "fallback_reason": llm_res.get("error", "")}

    check = verify(answer, calls, cfg)
    return {
        "answer": check.get("verified_answer") or answer,
        "raw_answer": answer,
        **res,
        "tool_calls": [{k: v for k, v in c.items() if k != "output"} for c in calls],
        "verification": check,
    }


def run_advisor_agent(cfg: dict | None = None, urgent: bool = False, use_llm_brief: bool = False) -> dict:
    cfg = cfg or load_config()
    start = time.time()
    payload = select_playbooks(cfg, urgent=urgent)

    if use_llm_brief and LLMClient().is_available():
        qa = answer_question("Give a 3-sentence SRE briefing: anomalies, root cause, risk, top action. Cite line ids.", cfg=cfg)
        if not qa.get("fallback_used"):
            payload.update(executive_summary=qa["answer"], llm_provider=qa["provider"], llm_model=qa["model"])
            with open(cfg["paths"]["recommendations"], "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)

    summary = {
        "agent": "advisor",
        "recommendations": len(payload.get("recommendations", [])),
        "urgent": payload.get("urgent", False),
        "risk_level": payload.get("risk_level", "Low"),
        "seconds": round(time.time() - start, 1),
    }
    log.info(f"Done: {summary}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--llm-brief", action="store_true")
    args = parser.parse_args()
    run_advisor_agent(load_config(dataset_id=args.dataset), use_llm_brief=args.llm_brief)
