"""Incident grouping across correlated anomalies, trace IDs, and time windows."""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd


def build_incidents_from_findings(
    findings: List[Dict[str, Any]],
    gap_seconds: int = 600,
) -> List[Dict[str, Any]]:
    """Merge temporally close verified anomalies into correlated incident episodes."""
    active = [f for f in findings if f.get("verdict") in ("confirmed", "downgraded")]
    if not active:
        return []

    ordered = sorted(active, key=lambda x: pd.Timestamp(x["window_start"]))
    episodes: List[Dict[str, Any]] = []
    cur_group = [ordered[0]]

    for item in ordered[1:]:
        prev_end = pd.Timestamp(cur_group[-1]["window_end"])
        cur_start = pd.Timestamp(item["window_start"])
        if (cur_start - prev_end).total_seconds() <= gap_seconds:
            cur_group.append(item)
        else:
            episodes.append(_summarize_group(len(episodes) + 1, cur_group))
            cur_group = [item]

    episodes.append(_summarize_group(len(episodes) + 1, cur_group))
    return episodes


def _summarize_group(idx: int, group: List[Dict[str, Any]]) -> Dict[str, Any]:
    scopes = sorted({g["scope"] for g in group})
    peak = max(group, key=lambda g: g.get("score", 0.0))
    return {
        "incident_id": f"INC-{idx:03d}",
        "start": group[0]["window_start"],
        "end": max(group, key=lambda g: pd.Timestamp(g["window_end"]))["window_end"],
        "peak_window": peak["peak_window"],
        "max_score": round(float(peak.get("score", 0.0)), 4),
        "anomaly_count": len(group),
        "affected_scopes": scopes,
        "reasons": peak.get("reasons", [])[:3],
        "evidence": peak.get("evidence", [])[:4],
    }
