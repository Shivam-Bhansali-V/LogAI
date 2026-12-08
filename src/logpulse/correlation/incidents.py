"""Incident grouping: verified anomalies close in time become one incident."""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd

ACTIVE = ("confirmed", "downgraded")


def build_incidents_from_findings(
    findings: List[Dict[str, Any]],
    gap_seconds: int = 600,
) -> List[Dict[str, Any]]:
    """Merge temporally close confirmed/downgraded findings into incidents (contract Incident)."""
    active = [f for f in findings if f.get("verdict") in ACTIVE]
    if not active:
        return []

    ordered = sorted(active, key=lambda x: pd.Timestamp(x["window_start"]))
    groups: List[List[Dict[str, Any]]] = [[ordered[0]]]
    for item in ordered[1:]:
        prev_end = max(pd.Timestamp(g["window_end"]) for g in groups[-1])
        if (pd.Timestamp(item["window_start"]) - prev_end).total_seconds() <= gap_seconds:
            groups[-1].append(item)
        else:
            groups.append([item])
    return [_summarize_group(i + 1, g) for i, g in enumerate(groups)]


def _summarize_group(idx: int, group: List[Dict[str, Any]]) -> Dict[str, Any]:
    peak = max(group, key=lambda g: g.get("score", 0.0))
    line_ids: List[int] = []
    evidence: List[str] = []
    for g in sorted(group, key=lambda g: -g.get("score", 0.0)):
        for lid, ev in zip(g.get("evidence_line_ids", []), g.get("evidence", [])):
            if lid not in line_ids:
                line_ids.append(int(lid))
                evidence.append(ev)
    return {
        "incident_id": f"INC-{idx:03d}",
        "start": group[0]["window_start"],
        "end": max(group, key=lambda g: pd.Timestamp(g["window_end"]))["window_end"],
        "peak_window": peak["peak_window"],
        "max_score": round(float(peak.get("score", 0.0)), 4),
        "anomaly_count": len(group),
        "verdicts": sorted({g["verdict"] for g in group}),
        "affected_scopes": sorted({g["scope"] for g in group}),
        "type": peak.get("type", ""),
        "reasons": peak.get("reasons", [])[:4],
        "evidence": evidence[:8],
        "evidence_line_ids": line_ids[:8],
        "root_cause_candidates": [],
    }
