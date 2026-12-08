"""Writes the finished case: case_file.json, incident_report.md, graph.mmd, evaluation.json."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict

from logpulse import state as S
from logpulse.cyclic.casefile import ANOMALY, FORECAST, HYPOTHESIS, VERIFIED, CaseFile
from logpulse.cyclic.context import RunContext
from logpulse.evaluation.cyclic_eval import evaluate

def back_edges(case: CaseFile) -> Dict[str, int]:
    hist = [h for c in case.claims.values() for h in c.history]
    done = [r for r in case.requests if r.status == "done"]
    return {
        "1 Skeptic -> author -> Skeptic (revisions)": sum(c.revisions for c in case.claims.values()),
        "2 Investigator -> Sentinel -> Investigator (rescans)": sum(r.kind == "rescan" for r in done),
        "3 Investigator -> Forecaster (prediction tests)": sum(r.kind == "test_prediction" for r in done),
        "4 Sentinel <-> Forecaster disputes": len(case.disputes),
        "5 Commander -> agent (REOPEN)": sum(1 for h in hist if h.get("by") == "commander" and "reopened" in h.get("event", "")),
        "6 Author -> Commander appeals": len(case.appeals),
        "7 Human -> Commander -> agents (rejections)": case.human_rejections,
        "8 Reality -> Forecaster -> Skeptic (replay windows, scored forecasts)": len(case.forecast_scores) + max(0, case.replay_index),
    }


def _md(case: CaseFile, ev: Dict[str, Any]) -> str:
    rep = case.report
    L = [f"# Incident report — {case.run_id}", ""]
    L += [f"**Dataset:** {case.dataset_id} ({case.ingest.get('lines')} records, {case.ingest.get('first_timestamp')} → "
          f"{case.ingest.get('last_timestamp')}, {case.window_minutes}-min windows)  ",
          f"**Overall confidence:** {rep.get('overall_confidence')}" + (" — **LOW CONFIDENCE** (" + (case.stop_reason or "integrity/coverage") + ")" if case.low_confidence else ""),
          f"**Human decisions:** " + "; ".join(f"{d['decision']} ({d['note']})" for d in case.human_decisions) if case.human_decisions else "**Human decisions:** none", "",
          "## Executive summary", "", rep.get("executive_summary", ""), f"\n_source: {rep.get('summary_source')}, "
          f"report validation: {rep.get('report_validation', {}).get('claims')} claims checked, "
          f"{rep.get('report_validation', {}).get('unsupported')} unsupported removed; integrity ok: {rep.get('integrity_ok')}_", ""]
    rc = rep.get("root_cause")
    L += ["## Root cause", ""]
    if rc:
        hyp = next(h for h in case.by_kind(HYPOTHESIS, {VERIFIED}) if h.scope == rc["service"])
        t = hyp.data.get("prediction_test", {})
        L += [f"**{rc['service']}** (confidence {rc['confidence']}, version {rc['versions']}, first trouble {rc['earliest_onset']})", "",
              hyp.data.get("narrative", ""), "",
              f"- Testable prediction: {t.get('claim', 'n/a')} → **{t.get('result', 'n/a')}** "
              f"({t.get('observed_bad')} bad records vs {t.get('expected_bad')} expected)",
              f"- Candidates: " + ", ".join(f"{c['service']} ({c['score']})" for c in hyp.data.get("candidates", [])),
              f"- Rejected by operator: {', '.join(case.rejected_services) or 'none'}; ruled out on current data: {', '.join(case.ruled_out_services) or 'none'}", ""]
    else:
        L += ["No verified root cause.", ""]
    L += ["## Verified anomalies", "", "| claim | scope | window | score | evidence |", "|---|---|---|---|---|"]
    for a in rep.get("anomalies", []):
        L.append(f"| {a['id']} | {a['scope']} | {a['window_start']} → {a['window_end']} | {a['score']} | "
                 + ", ".join(f"L{i}" for i in a["evidence"]) + " |")
    L += ["", "## Forecasts", "", "| service | level | risk | horizon | p |", "|---|---|---|---|---|"]
    for f in rep.get("forecasts", []):
        L.append(f"| {f['service']} | {f['level']} | {f['risk_score']} | {f['horizon_minutes']} min | {f['probability']} |")
    if case.forecast_scores:
        L += ["", f"Past forecasts scored against reality (calibration now {case.forecaster_calibration}):", "",
              "| forecast | service | p | outcome | Brier |", "|---|---|---|---|---|"]
        L += [f"| {s['forecast']} | {s['service']} | {s['p']} | {s['outcome']} | {s['brier']} |" for s in case.forecast_scores]
    L += ["", "## Recommendations", ""]
    for r in rep.get("recommendations", []):
        L.append(f"- **{r['title']}** on `{r['target']}` ({r['priority']}, confidence {r['confidence']}): {r['action']} "
                 f"Evidence: {', '.join(f'L{i}' for i in r['cited_line_ids'])}")
    L += ["", "## How the agents got here", "", "### Back edges exercised", "", "| back edge | count |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in back_edges(case).items()]
    if case.disputes:
        L += ["", "### Disputes", ""] + [f"- {d.id} on {d.scope}: " + " → ".join(d.notes) for d in case.disputes]
    if case.advice.get("sections"):
        L += ["", "### Advisor brief (plain language, verified)", ""] + [f"- **{s['heading']}:** {s['text']}" for s in case.advice["sections"]]
    if case.precursors:
        L += ["", "### Precursor templates (Bonferroni p<0.05)", ""] + [
            f"- E{p['event_id']} lift {p['lift']}, hit rate {p['hit_rate']}, lead ~{p['median_lead_minutes']} min: {p['template'][:100]}" for p in case.precursors]
    if case.appeals:
        L += ["", "### Appeals", ""] + [f"- {a.id} on {a.claim_id}: {a.argument} → **{a.status}** ({a.decision_note})" for a in case.appeals]
    g = defaultdict(lambda: [0, 0])
    for e in case.guardrails:
        g[(e.agent, e.guardrail)][0 if e.passed else 1] += 1
    L += ["", "### Guardrails", "", "| agent | guardrail | passed | failed/blocked |", "|---|---|---|---|"]
    L += [f"| {a} | {n} | {p} | {f} |" for (a, n), (p, f) in sorted(g.items())]
    sc = [s for s in case.self_corrections if s.get("corrected")]
    L += ["", "### Self-corrections", "", f"{len(case.self_corrections)} self-check loops, {len(sc)} produced a correction.", ""]
    for s in sc[:12]:
        L.append(f"- {s['agent']} (round {s['round']}): {s.get('iterations')} iterations"
                 + (f", unsupported claims per draft {s['unsupported_per_iteration']}" if s.get("unsupported_per_iteration") else "")
                 + (f", claim {s['claim']}" if s.get("claim") else ""))
    L += ["", "### Router trace", "", "| # | agent | why | action |", "|---|---|---|---|"]
    for t in case.trace:
        L.append(f"| {t.step} | {t.agent} | {t.reason} | {t.action[:160].replace('|', '/')} |")
    L += ["", "### Claims", "", "| id | kind | author | status | v | conf | statement |", "|---|---|---|---|---|---|---|"]
    for c in case.claims.values():
        L.append(f"| {c.id} | {c.kind} | {c.author} | {c.status} | {c.version} | {c.confidence} | {c.statement[:110].replace('|', '/')} |")
    if ev.get("available"):
        L += ["", "## Offline check against OpenStack labels", "",
              f"Labelled anomalous VMs: {len(ev['labelled_vms'])}; flagged by verified anomaly windows: "
              f"{len(ev['labelled_vms_flagged'])} (recall {ev['recall']}, precision {ev['precision']} over {ev['flagged_vms']} flagged VMs "
              f"of {ev['vms_in_log']}). Labels are read only after the run."]
    L += ["", f"_LLM calls: {case.llm_calls}, LLM errors: {len(case.llm_errors)}, rounds: {case.round}, "
          f"elapsed: {case.elapsed():.0f}s_", ""]
    return "\n".join(L)


def write_outputs(case: CaseFile, out: Path, app=None) -> None:
    ev = evaluate(case)
    (out / "case_file.json").write_text(case.model_dump_json(indent=2), encoding="utf-8")
    (out / "evaluation.json").write_text(json.dumps(ev, indent=2), encoding="utf-8")
    (out / "incident_report.md").write_text(_md(case, ev), encoding="utf-8")
    if app is not None:
        (out / "graph.mmd").write_text(app.get_graph().draw_mermaid(), encoding="utf-8")
    stats = Counter(t.agent for t in case.trace)
    (out / "summary.json").write_text(json.dumps({
        "run_id": case.run_id, "dataset_id": case.dataset_id, "rounds": case.round, "steps_by_agent": stats, "back_edges": back_edges(case),
        "overall_confidence": case.report.get("overall_confidence"), "root_cause": (case.report.get("root_cause") or {}).get("service"),
        "low_confidence": case.low_confidence, "stop_reason": case.stop_reason, "llm_calls": case.llm_calls,
        "llm_errors": len(case.llm_errors), "evaluation": {k: v for k, v in ev.items() if k != "labelled_vms"},
        "elapsed_s": round(case.elapsed(), 1)}, indent=2), encoding="utf-8")
