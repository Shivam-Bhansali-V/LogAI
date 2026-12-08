"""Agent 3: Detective (Correlation & Enrichment) — builds timeline, dependency context, and NetworkX RCA graph."""

from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import networkx as nx
import pandas as pd
import pyarrow.parquet as pq

from logpulse import state as S
from logpulse.config import load_config, load_dependencies_config
from logpulse.logger import get_logger
from logpulse.correlation.incidents import build_incidents_from_findings

log = get_logger("detective")


def run_detective(cfg: dict | None = None) -> dict:
    """Correlate anomalies across services/traces/time and rank candidate root causes."""
    cfg = cfg or load_config()
    deps_cfg = load_dependencies_config()
    start = time.time()

    verified_path = Path(cfg["paths"]["verified"])
    findings_path = Path(cfg["paths"]["findings"])
    parsed_path = Path(cfg["paths"]["parsed"])

    with open(verified_path, "r", encoding="utf-8") as f:
        verified = json.load(f)
    with open(findings_path, "r", encoding="utf-8") as f:
        findings_doc = json.load(f)
    with open(cfg["paths"]["templates"], "r", encoding="utf-8") as f:
        catalog = json.load(f)

    event_names = {e["event_id"]: e["representative"] for e in catalog.get("events", [])}
    dep_map: Dict[str, List[str]] = deps_cfg.get("dependencies", {})
    env_meta = deps_cfg.get("environments", {}).get("default", {"environment": "production", "version": "unknown"})

    active_findings = [
        f for f in findings_doc.get("top_findings", []) or verified.get("findings", [])
        if f.get("verdict") in (S.CONFIRMED, S.DOWNGRADED)
    ]

    window_sec = int(cfg.get("correlation", {}).get("window_seconds", 300))
    incidents = build_incidents_from_findings(active_findings, gap_seconds=max(window_sec, 600))

    cols = [S.COL_TIMESTAMP, S.COL_COMPONENT, S.COL_MIDPLANE, S.COL_NODE, S.COL_LEVEL, S.COL_TRACE_ID, S.COL_EVENT_ID, S.COL_ERROR_CODE, S.COL_CONTENT]
    df = pq.read_table(parsed_path, columns=cols).to_pandas()
    df["is_severe"] = df[S.COL_LEVEL].isin(S.SEVERE_LEVELS)

    G = nx.DiGraph()
    timeline: List[Dict[str, Any]] = []
    max_timeline = int(cfg.get("correlation", {}).get("max_timeline_events", 150))

    # 1. Focus on severe/warning events inside active anomaly windows (or all severe events if none)
    if active_findings:
        mask = pd.Series(False, index=df.index)
        for af in active_findings[:15]:
            s, e = pd.Timestamp(af["window_start"]), pd.Timestamp(af["window_end"])
            mask |= (df[S.COL_TIMESTAMP] >= s) & (df[S.COL_TIMESTAMP] <= e)
        sub = df[mask & (df["is_severe"] | (df[S.COL_LEVEL] == "WARNING"))].copy()
        if sub.empty:
            sub = df[mask].head(300).copy()
    else:
        sub = df[df["is_severe"]].head(300).copy()

    if sub.empty:
        sub = df.head(100).copy()

    sub = sub.sort_values(S.COL_TIMESTAMP)

    # 2. Compute service/component statistics & earliest onset
    comp_stats: Dict[str, Dict[str, Any]] = {}
    for comp, grp in sub.groupby(S.COL_COMPONENT):
        comp_str = str(comp)
        sev_cnt = int(grp["is_severe"].sum())
        warn_cnt = int((grp[S.COL_LEVEL] == "WARNING").sum())
        earliest = grp[S.COL_TIMESTAMP].min()
        top_eid = int(grp[S.COL_EVENT_ID].value_counts().index[0])
        comp_stats[comp_str] = {
            "component": comp_str,
            "environment": env_meta.get("environment", "production"),
            "version": env_meta.get("version", "v1"),
            "total_events": int(len(grp)),
            "severe_events": sev_cnt,
            "warning_events": warn_cnt,
            "earliest_onset": str(earliest),
            "earliest_ts": earliest,
            "unique_traces": int(grp[S.COL_TRACE_ID].nunique()),
            "top_event_id": top_eid,
            "top_template": event_names.get(top_eid, ""),
            "dependencies_downstream": dep_map.get(comp_str, []),
        }
        G.add_node(
            f"svc:{comp_str}",
            kind="service",
            label=comp_str,
            severe_events=sev_cnt,
            total_events=int(len(grp)),
            earliest_onset=str(earliest),
            environment=env_meta.get("environment", "production"),
        )

    # 3. Add YAML dependency edges
    for src, targets in dep_map.items():
        if f"svc:{src}" in G:
            for tgt in targets:
                if f"svc:{tgt}" in G:
                    G.add_edge(f"svc:{src}", f"svc:{tgt}", relation="depends_on", weight=1.5)

    # 4. Add trace_id / temporal precedence edges across services & top templates
    trace_groups = sub[sub[S.COL_TRACE_ID].astype(str) != ""].groupby(S.COL_TRACE_ID)
    edge_weights: Dict[tuple[str, str], int] = defaultdict(int)
    for _, tgrp in trace_groups:
        comps = tgrp[S.COL_COMPONENT].astype(str).tolist()
        for a, b in zip(comps, comps[1:]):
            if a != b:
                edge_weights[(f"svc:{a}", f"svc:{b}")] += 1

    # Temporal precedence across component onset times
    ordered_comps = sorted(comp_stats.values(), key=lambda x: x["earliest_ts"])
    for i, c1 in enumerate(ordered_comps):
        for c2 in ordered_comps[i + 1 : i + 4]:
            delta = (c2["earliest_ts"] - c1["earliest_ts"]).total_seconds()
            if 0 <= delta <= window_sec:
                G.add_edge(
                    f"svc:{c1['component']}",
                    f"svc:{c2['component']}",
                    relation="precedes",
                    delta_seconds=round(delta, 1),
                    weight=1.0,
                )

    for (u, v), w in list(edge_weights.items())[:40]:
        if G.has_edge(u, v):
            G[u][v]["weight"] = float(G[u][v].get("weight", 1.0)) + w
        else:
            G.add_edge(u, v, relation="shared_trace", weight=float(w))

    # 5. Add top severe template nodes connected to their emitting services
    top_ev_rows = sub[sub["is_severe"]].groupby([S.COL_EVENT_ID, S.COL_COMPONENT]).size().sort_values(ascending=False).head(12)
    for (eid, comp), cnt in top_ev_rows.items():
        ev_node = f"evt:{int(eid)}"
        tmpl = event_names.get(int(eid), f"Event {eid}")
        if ev_node not in G:
            G.add_node(ev_node, kind="event", label=tmpl[:64], event_id=int(eid), count=int(cnt))
        G.add_edge(f"svc:{comp}", ev_node, relation="emits", weight=float(cnt))

    # 6. Rank candidate root causes by earliest onset + downstream impact (out_degree / centrality) + severity
    try:
        pr = nx.pagerank(G.reverse(copy=True)) if len(G) > 0 else {}
    except Exception:
        pr = {n: 0.1 for n in G.nodes()}

    min_ts = min((c["earliest_ts"] for c in comp_stats.values()), default=pd.Timestamp.now("UTC").tz_localize(None))
    max_ts = max((c["earliest_ts"] for c in comp_stats.values()), default=min_ts)
    span = max(1.0, (max_ts - min_ts).total_seconds())

    root_causes: List[Dict[str, Any]] = []
    for comp_str, st in comp_stats.items():
        node_id = f"svc:{comp_str}"
        earliness = 1.0 - ((st["earliest_ts"] - min_ts).total_seconds() / span)
        out_deg = G.out_degree(node_id) if node_id in G else 0
        downstream_impact = min(1.0, (out_deg / max(1, len(comp_stats))) + float(pr.get(node_id, 0.0)))
        sev_factor = min(1.0, st["severe_events"] / max(1, sum(x["severe_events"] for x in comp_stats.values())))
        rc_score = round(0.40 * earliness + 0.35 * downstream_impact + 0.25 * sev_factor, 4)

        root_causes.append({
            "rank": 0,
            "service": comp_str,
            "root_cause_score": rc_score,
            "earliest_onset": st["earliest_onset"],
            "severe_events": st["severe_events"],
            "warning_events": st["warning_events"],
            "downstream_services": list(G.successors(node_id)) if node_id in G else [],
            "environment": st["environment"],
            "version": st["version"],
            "top_template": st["top_template"],
            "rationale": (
                f"Earliest severe onset at {st['earliest_onset']} with {st['severe_events']} severe events "
                f"and {out_deg} downstream causal/dependency links."
            ),
        })

    root_causes.sort(key=lambda r: -r["root_cause_score"])
    for i, rc in enumerate(root_causes, start=1):
        rc["rank"] = i

    # 7. Build bounded timeline
    step = max(1, len(sub) // max_timeline)
    for _, row in sub.iloc[::step].head(max_timeline).iterrows():
        timeline.append({
            "timestamp": str(row[S.COL_TIMESTAMP]),
            "service": str(row[S.COL_COMPONENT]),
            "node": str(row[S.COL_NODE]),
            "level": str(row[S.COL_LEVEL]),
            "trace_id": str(row[S.COL_TRACE_ID]),
            "event_id": int(row[S.COL_EVENT_ID]),
            "template": event_names.get(int(row[S.COL_EVENT_ID]), "")[:100],
            "message": str(row[S.COL_CONTENT])[:160],
        })

    graph_payload = {
        "nodes": [
            {"id": n, **G.nodes[n], "degree": int(G.degree(n))}
            for n in list(G.nodes())[: int(cfg.get("correlation", {}).get("max_graph_nodes", 45))]
        ],
        "edges": [
            {"source": u, "target": v, **data}
            for u, v, data in G.edges(data=True)
        ],
    }

    correlation_payload = {
        "incidents": incidents,
        "root_causes": root_causes[:10],
        "timeline": timeline,
        "graph_stats": {"nodes": G.number_of_nodes(), "edges": G.number_of_edges()},
        "environment": env_meta,
    }

    with open(cfg["paths"]["evidence_graph"], "w", encoding="utf-8") as f:
        json.dump(graph_payload, f, indent=2)
    with open(cfg["paths"]["correlation"], "w", encoding="utf-8") as f:
        json.dump(correlation_payload, f, indent=2)

    summary = {
        "agent": "detective",
        "incidents": len(incidents),
        "root_causes": len(root_causes),
        "top_root_cause": root_causes[0]["service"] if root_causes else "none",
        "graph_nodes": G.number_of_nodes(),
        "graph_edges": G.number_of_edges(),
        "seconds": round(time.time() - start, 1),
    }
    log.info(f"Done: {summary}")
    return summary


if __name__ == "__main__":
    run_detective()
