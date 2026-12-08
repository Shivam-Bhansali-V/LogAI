"""Agent 5: Preventive Advisor — deterministic playbooks + Groq tool-calling QA."""

from __future__ import annotations

import argparse
import json
import time
from typing import Any, Dict, List

from logpulse.config import load_config, load_dependencies_config
from logpulse.correlation.evidence_store import EvidenceStore
from logpulse.llm.client import LLMClient
from logpulse.logger import get_logger
from logpulse.tools.advisor_tools import TOOL_SCHEMAS, build_tool_executor

log = get_logger("advisor")

SYSTEM_PROMPT = """You are LogPulse Advisor, a principal SRE & Predictive Incident Intelligence agent.
Ground EVERY statement in tool outputs. Never fabricate timestamps, template IDs, or metrics.
If evidence is insufficient, state that explicitly.
Structure responses crisply with:
1. **Current System State** (cited anomalies, timestamps, affected services)
2. **Root Cause & Risk Assessment** (earliest onset, SHAP drivers, risk level, time-to-failure)
3. **Recommended Preventive Actions** (concrete steps with confidence and expected impact)
"""


def select_playbooks(cfg: dict, urgent: bool = False) -> Dict[str, Any]:
    store = EvidenceStore(cfg)
    deps_cfg = load_dependencies_config()
    playbooks = deps_cfg.get("playbooks", [])

    findings = store.load_json("findings", {})
    corr = store.load_json("correlation", {})
    pred = store.load_json("prediction", {})

    top_findings = findings.get("top_findings", [])
    root_causes = corr.get("root_causes", [])
    risk_level = pred.get("overall_risk_level", "Low")
    risk_score = float(pred.get("overall_risk_score", 0.0))

    if not top_findings and risk_level == "Low":
        pb_healthy = next((p for p in playbooks if p["id"] == "PB-05"), None)
        recs = [
            {
                "playbook_id": pb_healthy["id"] if pb_healthy else "PB-05",
                "title": pb_healthy["name"] if pb_healthy else "Routine Monitoring",
                "action": pb_healthy["action"] if pb_healthy else "Continue automated baseline monitoring.",
                "expected_impact": pb_healthy["expected_impact"] if pb_healthy else "Maintains baseline SLOs.",
                "confidence": 0.92,
                "priority": "Low",
                "cited_evidence": ["No confirmed anomaly episodes detected across active windows."],
            }
        ]
        summary = "System is operating within nominal baselines with low failure risk. Routine monitoring recommended."
        payload = {"urgent": False, "risk_level": "Low", "risk_score": risk_score, "recommendations": recs, "executive_summary": summary}
        with open(cfg["paths"]["recommendations"], "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        return payload

    signal_corpus = " ".join(
        [r for f in top_findings[:5] for r in f.get("reasons", [])]
        + [rc.get("top_template", "") + " " + rc.get("service", "") for rc in root_causes[:3]]
        + [s.get("feature", "") for s in pred.get("shap_top_features", [])]
    ).lower()

    citations = [f"Window {f['peak_window']} ({f['scope']}, score={f['score']})" for f in top_findings[:3]]
    if root_causes:
        rc0 = root_causes[0]
        citations.append(f"Root cause candidate: {rc0['service']} onset {rc0['earliest_onset']}")

    recs: List[Dict[str, Any]] = []
    for pb in playbooks:
        if pb["id"] == "PB-05":
            continue
        triggers = pb.get("triggers", [])
        hits = sum(1 for t in triggers if t in signal_corpus)
        if hits > 0 or (urgent and pb["id"] in ("PB-01", "PB-02")):
            conf = round(min(0.95, float(pb.get("base_confidence", 0.75)) + 0.03 * hits), 2)
            recs.append({
                "playbook_id": pb["id"],
                "title": pb["name"],
                "action": pb["action"],
                "expected_impact": pb["expected_impact"],
                "confidence": conf,
                "priority": "High" if (urgent or risk_level == "High") else "Medium",
                "cited_evidence": citations[:3],
            })

    if not recs and playbooks:
        pb0 = playbooks[0]
        recs.append({
            "playbook_id": pb0["id"],
            "title": pb0["name"],
            "action": pb0["action"],
            "expected_impact": pb0["expected_impact"],
            "confidence": pb0.get("base_confidence", 0.78),
            "priority": risk_level,
            "cited_evidence": citations[:2] or ["Elevated anomaly signal detected."],
        })

    top_rc = root_causes[0]["service"] if root_causes else "system-wide"
    ttf = pred.get("time_to_failure", {})
    ttf_txt = f" Estimated time-to-failure: {ttf['estimated_minutes']} min." if ttf.get("estimated_minutes") is not None else ""
    exec_summary = (
        f"Risk posture is {risk_level} (score={risk_score:.2f}). Primary suspected root cause: {top_rc}. "
        f"{len(top_findings)} verified anomaly episode(s) correlated.{ttf_txt}"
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


def _deterministic_fallback_answer(question: str, cfg: dict) -> str:
    store = EvidenceStore(cfg)
    findings = store.load_json("findings", {})
    corr = store.load_json("correlation", {})
    pred = store.load_json("prediction", {})
    recs = store.load_json("recommendations", {})

    top = findings.get("top_findings", [])
    rcs = corr.get("root_causes", [])
    risk = pred.get("overall_risk_level", "Unknown")
    score = pred.get("overall_risk_score", 0.0)
    ttf = pred.get("time_to_failure", {})

    parts = [f"### LogPulse Diagnostic Summary (Deterministic Fallback)\n**Query:** {question}\n"]
    parts.append(f"**1. Current Risk & Anomalies:** Overall risk is **{risk}** (score `{score}`). Verified anomalies: `{len(top)}`.")
    if top:
        f0 = top[0]
        parts.append(f"- Peak anomaly at `{f0['peak_window']}` on `{f0['scope']}` ({'; '.join(f0['reasons'][:2])}).")
    if rcs:
        rc0 = rcs[0]
        parts.append(f"\n**2. Root Cause Candidate:** `{rc0['service']}` (score `{rc0['root_cause_score']}`, earliest onset `{rc0['earliest_onset']}`, severe events `{rc0['severe_events']}`).")
    if ttf.get("estimated_minutes") is not None:
        parts.append(f"- Trend Time-to-Failure: `{ttf['estimated_minutes']} min` (band `{ttf['band_low_minutes']}–{ttf['band_high_minutes']} min`).")
    if recs.get("recommendations"):
        parts.append("\n**3. Recommended Preventive Actions:**")
        for r in recs["recommendations"][:3]:
            parts.append(f"- **[{r['priority']}] {r['title']}** (confidence `{r['confidence']}`): {r['action']} *Impact:* {r['expected_impact']}")
    return "\n".join(parts)


def answer_question(question: str, cfg: dict | None = None) -> Dict[str, Any]:
    cfg = cfg or load_config()
    client = LLMClient()
    executor = build_tool_executor(cfg)

    llm_res = client.chat_with_tools(
        system_prompt=SYSTEM_PROMPT,
        user_prompt=question,
        tools=TOOL_SCHEMAS,
        tool_executor=executor,
        max_rounds=5,
    )

    if llm_res.get("ok") and llm_res.get("content"):
        return {
            "answer": llm_res["content"],
            "provider": llm_res["provider"],
            "model": llm_res.get("model", ""),
            "tool_calls": llm_res.get("tool_calls", []),
            "fallback_used": False,
        }

    return {
        "answer": _deterministic_fallback_answer(question, cfg),
        "provider": "rule_fallback",
        "model": "deterministic",
        "tool_calls": llm_res.get("tool_calls", []),
        "fallback_used": True,
        "fallback_reason": llm_res.get("error", ""),
    }


def run_advisor_agent(cfg: dict | None = None, urgent: bool = False, use_llm_brief: bool = False) -> dict:
    cfg = cfg or load_config()
    start = time.time()
    payload = select_playbooks(cfg, urgent=urgent)

    if use_llm_brief:
        client = LLMClient()
        if client.is_available():
            qa = answer_question(
                "Provide a concise 3-sentence SRE briefing of current anomalies, root cause, failure risk, and top action.",
                cfg=cfg,
            )
            if not qa.get("fallback_used"):
                payload["executive_summary"] = qa["answer"]
                payload["llm_provider"] = qa["provider"]
                payload["llm_model"] = qa["model"]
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
