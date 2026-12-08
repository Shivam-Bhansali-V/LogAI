"""Offline accuracy comparison on OpenStack: linear 5-agent pipeline vs the cyclic orchestration.

Reads labels (anomaly_labels.txt), so it lives in evaluation/ and runs only AFTER both runs have
finished; no agent sees its output. Both pipelines are scored on the same 1-minute window grid
with the same code (evaluation.metrics.score), plus a VM-level score (labelled VM ids), the any-error
baseline and chance (random flags at the same rate).

Also reports label-free QUALITY measures of the cyclic orchestration itself: how many raised claims
the Skeptic filtered, guardrail pass rates, self-correction, forecast calibration (Brier), evidence
grounding of the report, back edges exercised, cost (LLM calls, seconds).
"""

from __future__ import annotations

import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from logpulse import state as S
from logpulse.evaluation.labels import group_incidents, truth_frame
from logpulse.evaluation.metrics import chance, score, window_truth

UUID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
H, G, C = pd.Timedelta("60min"), pd.Timedelta("30min"), pd.Timedelta("60min")
# OpenStack incidents are short (a failed VM boot); 60-min horizons would let one flag "catch" everything.
H_SHORT = pd.Timedelta("5min")
KEYS = ("flagged_windows", "window_precision", "window_recall", "window_f1", "incident_recall", "alarms",
        "alarm_precision", "false_alarms_per_day", "early_recall", "median_lead_minutes")


def _grid(run: Path) -> Tuple[pd.DatetimeIndex, int]:
    meta = json.loads((run / "run_meta.json").read_text(encoding="utf-8"))
    minutes = int(meta.get("window_minutes", 1))
    return pd.DatetimeIndex(pd.read_parquet(run / "features.parquet")["window"]), minutes


def _flags(grid: pd.DatetimeIndex, minutes: int, spans: Iterable[Tuple[str, str]]) -> np.ndarray:
    flags = np.zeros(len(grid), dtype=bool)
    step = pd.Timedelta(minutes=minutes)
    for s, e in spans:
        s, e = pd.Timestamp(s), pd.Timestamp(e)
        flags |= np.asarray((grid + step > s) & (grid < e))
    return flags


def _vm_score(run: Path, grid: pd.DatetimeIndex, minutes: int, flags: np.ndarray, labelled: set) -> Dict[str, Any]:
    """VMs whose non-routine records fall in flagged windows vs the labelled VM ids."""
    df = pq.read_table(run / "parsed.parquet", columns=[S.COL_TIMESTAMP, S.COL_ENTITY, S.COL_LEVEL]).to_pandas()
    df = df[df[S.COL_ENTITY].astype(str).str.startswith("vm:")]
    win = df[S.COL_TIMESTAMP].dt.floor(f"{minutes}min")
    on = set(grid[flags])
    vms_all = set(df[S.COL_ENTITY].astype(str).str[3:])
    flagged = set(df.loc[win.isin(on), S.COL_ENTITY].astype(str).str[3:])
    tp = flagged & labelled
    p = len(tp) / len(flagged) if flagged else 0.0
    r = len(tp) / len(labelled) if labelled else 0.0
    return {"vms_in_log": len(vms_all), "labelled_vms": len(labelled), "flagged_vms": len(flagged), "labelled_flagged": len(tp),
            "vm_precision": round(p, 4), "vm_recall": round(r, 4), "vm_f1": round(2 * p * r / (p + r), 4) if p + r else 0.0,
            "vm_base_rate": round(len(labelled & vms_all) / max(1, len(vms_all)), 4)}


def _score_all(name: str, run: Path, grid, minutes, flags, wtruth, incidents, labelled, kind: str) -> Dict[str, Any]:
    s60 = score(grid, flags, wtruth, incidents, minutes, H, G, C)
    s5 = score(grid, flags, wtruth, incidents, minutes, H_SHORT, pd.Timedelta("5min"), pd.Timedelta("5min"))
    return {"name": name, "kind": kind, **{k: s60.get(k) for k in KEYS},
            "incident_recall_5min": s5.get("incident_recall"), "alarm_precision_5min": s5.get("alarm_precision"),
            **_vm_score(run, grid, minutes, flags, labelled)}


def _quality(case: Dict[str, Any], summary: Dict[str, Any]) -> Dict[str, Any]:
    claims = list(case["claims"].values())
    by_kind = Counter(c["kind"] for c in claims)
    verified = Counter(c["kind"] for c in claims if c["status"] == "verified")
    anomalies = [c for c in claims if c["kind"] == "anomaly"]
    filtered = [c for c in anomalies if c["status"] in ("rejected_final", "superseded")]
    revised = [c for c in claims if c.get("revisions", 0) > 0]
    rescued = [c for c in revised if c["status"] == "verified"]
    g = case.get("guardrails", [])
    gpass = sum(1 for x in g if x["passed"])
    scores = case.get("forecast_scores", [])
    brier = round(float(np.mean([s["brier"] for s in scores])), 4) if scores else None
    base_rate = float(np.mean([s["outcome"] for s in scores])) if scores else None
    brier_ref = round(base_rate * (1 - base_rate), 4) if scores else None  # always predicting the base rate
    sc = case.get("self_corrections", [])
    rep = case.get("report", {})
    appeals = case.get("appeals", [])
    hyps = [c for c in claims if c["kind"] == "hypothesis"]
    rc_changes = sum(1 for h in hyps for ev in h.get("history", []) if "alternative" in str(ev.get("note", "")).lower()
                     or "switched" in str(ev.get("note", "")).lower())
    return {
        "rounds": case.get("round"), "seconds": summary.get("elapsed_s"), "llm_calls": case.get("llm_calls"),
        "llm_errors": len(case.get("llm_errors", [])),
        "claims_raised": dict(by_kind), "claims_verified": dict(verified),
        "skeptic_filter_rate": round(len(filtered) / max(1, len(anomalies)), 3),
        "claims_revised": len(revised), "revised_then_verified": len(rescued),
        "guardrail_checks": len(g), "guardrail_pass_rate": round(gpass / max(1, len(g)), 3),
        "guardrails_by_name": dict(Counter(x["guardrail"] for x in g)),
        "self_correction_loops": len(sc), "self_corrections_that_changed_output": sum(1 for x in sc if x.get("corrected")),
        "report_unsupported_claims": rep.get("report_validation", {}).get("unsupported"),
        "report_claims_checked": rep.get("report_validation", {}).get("claims"),
        "integrity_ok": rep.get("integrity_ok"),
        "forecasts_scored": len(scores), "forecast_brier": brier, "forecast_brier_base_rate": brier_ref,
        "forecaster_calibration": case.get("forecaster_calibration"),
        "appeals": len(appeals), "appeals_granted": sum(1 for a in appeals if a["status"] == "granted"),
        "disputes": len(case.get("disputes", [])), "human_rejections": case.get("human_rejections", 0),
        "root_cause": (rep.get("root_cause") or {}).get("service"), "root_cause_confidence": rep.get("overall_confidence"),
        "root_cause_switches": rc_changes, "back_edges": summary.get("back_edges", {}),
        "back_edges_fired": sum(1 for v in summary.get("back_edges", {}).values() if v),
        "stop_reason": case.get("stop_reason") or "",
    }


def compare(linear_run: Path, cyclic_runs: List[Path], label_file: Path, out_dir: Path) -> Dict[str, Any]:
    linear_run = Path(linear_run)
    labelled = set(UUID_RE.findall(Path(label_file).read_text(encoding="utf-8").lower()))
    grid, minutes = _grid(linear_run)
    truth = truth_frame(linear_run, "openstack", str(label_file))
    incidents = group_incidents(truth, G)
    wtruth = window_truth(grid, truth, minutes)

    rows: List[Dict[str, Any]] = []
    findings = json.loads((linear_run / "verified.json").read_text(encoding="utf-8")).get("findings", [])
    for name, verdicts in (("Linear · confirmed", {"confirmed"}), ("Linear · confirmed+downgraded", {"confirmed", "downgraded"})):
        fl = _flags(grid, minutes, [(f["window_start"], f["window_end"]) for f in findings if f.get("verdict") in verdicts])
        rows.append(_score_all(name, linear_run, grid, minutes, fl, wtruth, incidents, labelled, "linear"))
    main_flags = _flags(grid, minutes, [(f["window_start"], f["window_end"]) for f in findings
                                        if f.get("verdict") in {"confirmed", "downgraded"}])

    quality = []
    for run in cyclic_runs:
        run = Path(run)
        case = json.loads((run / "case_file.json").read_text(encoding="utf-8"))
        summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
        anoms = [c for c in case["claims"].values() if c["kind"] == "anomaly"]
        tag = f"{'LLM' if case.get('llm_calls') else 'offline'} {run.name[-6:]}"
        raised = _flags(grid, minutes, [(c["window_start"], c["window_end"]) for c in anoms])
        ver = _flags(grid, minutes, [(c["window_start"], c["window_end"]) for c in anoms if c["status"] == "verified"])
        rows.append(_score_all(f"Cyclic · raised by Sentinel ({tag})", run, grid, minutes, raised, wtruth, incidents, labelled, "cyclic_raw"))
        rows.append(_score_all(f"Cyclic · verified by Skeptic ({tag})", run, grid, minutes, ver, wtruth, incidents, labelled, "cyclic"))
        quality.append({"run_id": run.name, **_quality(case, summary)})

    lv = pq.read_table(linear_run / "parsed.parquet", columns=[S.COL_TIMESTAMP, S.COL_LEVEL]).to_pandas()
    err_w = lv.loc[lv[S.COL_LEVEL].isin(S.SEVERE_LEVELS), S.COL_TIMESTAMP].dt.floor(f"{minutes}min").unique()
    any_err = np.asarray(grid.isin(err_w))
    rows.append(_score_all("Baseline · any ERROR in window", linear_run, grid, minutes, any_err, wtruth, incidents, labelled, "baseline"))
    ch = chance(grid, main_flags, wtruth, incidents, minutes, H, G, C)

    result = {
        "dataset": "openstack_abnormal", "evaluated_at": datetime.now().isoformat(timespec="seconds"),
        "window_minutes": minutes, "windows": len(grid), "abnormal_windows": int(wtruth.sum()),
        "incidents": len(incidents), "labelled_vms": len(labelled), "abnormal_records": int(truth["abnormal"].sum()),
        "settings": {"horizon": "60min (and 5min)", "gap": "30min", "clean_before": "60min", "warmup": 0.1},
        "rows": rows, "chance_at_linear_rate": {k: ch.get(k) for k in ("window_precision", "window_recall", "incident_recall", "alarm_precision")},
        "quality": quality, "linear_run": str(linear_run), "cyclic_runs": [str(p) for p in cyclic_runs],
        "notes": [
            "Labels are VM ids from anomaly_labels.txt; a window is abnormal when it holds a record of a labelled VM.",
            "Read only here, after both runs finished. No agent in either pipeline sees them.",
            "'raised by Sentinel' = every anomaly claim before the Skeptic; 'verified' = what survived the loop.",
        ],
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "openstack_comparison.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    (out_dir / "openstack_comparison.md").write_text(to_markdown(result), encoding="utf-8")
    return result


def to_markdown(r: Dict[str, Any]) -> str:
    cols = ["window_precision", "window_recall", "window_f1", "incident_recall_5min", "alarm_precision_5min",
            "false_alarms_per_day", "vm_precision", "vm_recall", "vm_f1", "flagged_windows"]
    L = [f"# OpenStack accuracy: linear vs cyclic orchestration", "",
         f"{r['windows']} one-minute windows, {r['abnormal_windows']} abnormal, {r['incidents']} incident(s) "
         f"(30-min gap), {r['labelled_vms']} labelled VM(s), {r['abnormal_records']} abnormal records.", "",
         "| detector | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for row in r["rows"]:
        L.append(f"| {row['name']} | " + " | ".join("" if row.get(c) is None else str(row.get(c)) for c in cols) + " |")
    L += ["", f"Chance at the linear flag rate: {r['chance_at_linear_rate']}", "", "## Orchestration quality (label-free)", ""]
    for q in r["quality"]:
        L.append(f"### {q['run_id']}")
        for k, v in q.items():
            if k not in ("run_id", "guardrails_by_name", "back_edges"):
                L.append(f"- {k}: {v}")
        L.append("")
    L += ["## Notes", ""] + [f"- {n}" for n in r["notes"]]
    return "\n".join(L)
