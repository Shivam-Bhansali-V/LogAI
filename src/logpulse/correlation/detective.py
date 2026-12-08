"""Agent 3: Detective — incidents, a timeline and root causes ranked on a "precedes" graph.

The graph is learned from the log itself, never from a hand-written topology:
for each pair of units (services, or templates when the log has a single
service) A -> B, with "trouble" = error/failure or rare-template records,

    support(A, B) = windows where A has trouble and B's trouble starts after A's onset
                    within HORIZON windows
    lift(A, B)    = P(B follows | A) / P(B within HORIZON windows of a random window)

An edge is kept when support >= MIN_SUPPORT and lift >= MIN_LIFT. Root causes are
the units active in incidents, ranked by earliness, downstream reach on the
graph and severity.
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from typing import Any, Dict, List

import networkx as nx
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from logpulse import state as S
from logpulse.config import load_config
from logpulse.correlation.incidents import build_incidents_from_findings
from logpulse.detection.signals import FAILURE_RE, RARE_BELOW, routine_failure_events
from logpulse.logger import get_logger
from logpulse.runmeta import window_minutes

log = get_logger("detective")

HORIZON_WINDOWS = 2
MIN_SUPPORT = 2
MIN_LIFT = 1.5
MAX_UNITS = 60
EVIDENCE_PER_CAUSE = 5


def load_trouble(cfg: dict, minutes: int, evidence_ids: set | None = None) -> pd.DataFrame:
    """Records that look like trouble, with their window: a severe level, failure text that is not
    routine background (see routine_failure_events), a rare template, or a line cited by a verified
    anomaly. The last matters when failures are silent: OpenStack's slow spawns are INFO lines."""
    cols = [S.COL_LINE_ID, S.COL_TIMESTAMP, S.COL_COMPONENT, S.COL_LEVEL, S.COL_EVENT_ID, S.COL_CONTENT]
    df = pq.read_table(cfg["paths"]["parsed"], columns=cols).to_pandas()
    window = df[S.COL_TIMESTAMP].dt.floor(f"{minutes}min")
    rare = df.groupby(S.COL_EVENT_ID).cumcount() < RARE_BELOW
    severe = df[S.COL_LEVEL].isin(S.SEVERE_LEVELS)
    failure = (df[S.COL_LEVEL] != "DEBUG") & df[S.COL_CONTENT].astype(str).str.slice(0, 400).str.contains(FAILURE_RE, na=False)
    failure &= ~df[S.COL_EVENT_ID].isin(routine_failure_events(df, window))
    verified = df[S.COL_LINE_ID].isin(evidence_ids or set())
    out = df[severe | failure | rare | verified].copy()
    out["severe"] = (severe | failure | verified)[out.index]
    out["window"] = window[out.index]
    out[S.COL_COMPONENT] = out[S.COL_COMPONENT].astype(str).replace("", "unknown")
    del df
    return out


def learn_precedes_graph(trouble: pd.DataFrame, unit_col: str, grid: pd.DatetimeIndex, minutes: int) -> List[Dict[str, Any]]:
    onset = trouble.groupby(["window", unit_col])[S.COL_TIMESTAMP].min().unstack()
    onset = onset.reindex(grid)
    units = trouble[unit_col].value_counts().index[:MAX_UNITS]
    onset = onset[[u for u in units if u in onset.columns]]
    n = len(grid)
    if n < 3 or onset.shape[1] < 2:
        return []
    active = onset.notna().to_numpy()
    times = onset.to_numpy(dtype="datetime64[ns]")
    horizon = pd.Timedelta(minutes=minutes * HORIZON_WINDOWS).to_timedelta64()

    # base rate: B shows trouble somewhere in a window span of HORIZON+1 windows
    cs = np.vstack([np.zeros((1, active.shape[1])), np.cumsum(active, axis=0)])
    idx = np.arange(n)
    hi = np.minimum(idx + HORIZON_WINDOWS + 1, n)
    base = ((cs[hi] - cs[idx]) > 0).mean(axis=0)

    edges = []
    names = list(onset.columns)
    for a in range(len(names)):
        rows_a = np.where(active[:, a])[0]
        if len(rows_a) < MIN_SUPPORT:
            continue
        for b in range(len(names)):
            if a == b or base[b] <= 0:
                continue
            follows, lags = 0, []
            for w in rows_a:
                t0 = times[w, a]
                seg = times[w : min(w + HORIZON_WINDOWS + 1, n), b]
                seg = seg[~np.isnat(seg)]
                after = seg[(seg > t0) & (seg <= t0 + horizon)]
                if len(after):
                    follows += 1
                    lags.append((after.min() - t0) / np.timedelta64(1, "s"))
            if follows < MIN_SUPPORT:
                continue
            lift = (follows / len(rows_a)) / base[b]
            if lift >= MIN_LIFT:
                edges.append({
                    "source": str(names[a]), "target": str(names[b]), "relation": "precedes",
                    "lift": round(float(lift), 3), "support": int(follows),
                    "confidence": round(follows / len(rows_a), 3),
                    "lag_seconds": round(float(np.median(lags)), 1),
                })
    return edges


def rank_root_causes(sub: pd.DataFrame, unit_col: str, G: nx.DiGraph, names: Dict[int, str]) -> List[Dict[str, Any]]:
    if sub.empty:
        return []
    t_min, t_max = sub[S.COL_TIMESTAMP].min(), sub[S.COL_TIMESTAMP].max()
    span = max(1.0, (t_max - t_min).total_seconds())
    total_sev = max(1, int(sub["severe"].sum()))
    units = set(sub[unit_col])
    try:
        reach = nx.pagerank(G.reverse(copy=True), weight="lift") if G.number_of_edges() else {}
    except Exception:
        reach = {}
    rows = []
    for unit, g in sub.groupby(unit_col):
        onset = g[S.COL_TIMESTAMP].min()
        earliness = 1.0 - (onset - t_min).total_seconds() / span
        downstream = [v for v in G.successors(unit) if v in units] if unit in G else []
        down_score = min(1.0, len(downstream) / max(1, len(units) - 1) + float(reach.get(unit, 0.0)))
        sev = int(g["severe"].sum())
        score = 0.4 * earliness + 0.35 * down_score + 0.25 * sev / total_sev
        top_eid = int(g[S.COL_EVENT_ID].value_counts().index[0])
        ev = g.sort_values(["severe", S.COL_TIMESTAMP], ascending=[False, True])
        rows.append({
            "service": str(unit),
            "root_cause_score": round(float(score), 4),
            "earliest_onset": str(onset),
            "severe_events": sev,
            "downstream_services": downstream,
            "top_template": names.get(top_eid, ""),
            "evidence_line_ids": [int(x) for x in ev[S.COL_LINE_ID].head(EVIDENCE_PER_CAUSE)],
            "rationale": (
                f"first trouble at {onset}, {sev} abnormal record(s) (errors, failures, verified anomaly evidence), precedes "
                f"{len(downstream)} other affected unit(s) on the learned graph"
                + (f" ({', '.join(downstream[:3])})" if downstream else "")
            ),
        })
    rows.sort(key=lambda r: -r["root_cause_score"])
    for i, r in enumerate(rows):
        r["rank"] = i + 1
        nxt = rows[i + 1]["root_cause_score"] if i + 1 < len(rows) else 0.0
        r["margin"] = round(r["root_cause_score"] - nxt, 4)
    return [{"rank": r.pop("rank"), **r} for r in rows]


TEMPLATES_PER_SERVICE = 3
MAX_ENTITY_NODES = 8


def _enrich_graph(graph: dict, focus: pd.DataFrame, unit_col: str, multi: bool, names: Dict[int, str],
                  findings: List[dict], trouble: pd.DataFrame, root_causes: List[dict]) -> None:
    """Make the graph say what happened, not only which service preceded which:
    service -> the templates it emitted in the incidents ("emits"), and each abnormal entity of a
    verified finding (a VM, an IP) -> the service that logged its abnormal lines ("logged_by")."""
    nodes, edges = graph["nodes"], graph["edges"]
    ids = {n["id"] for n in nodes}
    rank = {r["service"]: r for r in root_causes}
    for n in nodes:
        r = rank.get(n["id"])
        if r:
            n.update({"rank": r["rank"], "root_cause_score": r["root_cause_score"], "earliest_onset": r["earliest_onset"]})
    if multi and not focus.empty:
        for svc in [n["id"] for n in nodes if n["kind"] == "service"]:
            g = focus[focus[unit_col] == svc]
            for eid, cnt in g[S.COL_EVENT_ID].value_counts().head(TEMPLATES_PER_SERVICE).items():
                tid = f"T{int(eid)}"
                if tid not in ids:
                    sub = focus[focus[S.COL_EVENT_ID] == eid]
                    nodes.append({"id": tid, "kind": "template", "label": names.get(int(eid), tid)[:80],
                                  "count": int(len(sub)), "severe_lines": int(sub["severe"].sum()),
                                  "first_seen": str(sub[S.COL_TIMESTAMP].min())})
                    ids.add(tid)
                edges.append({"source": svc, "target": tid, "relation": "emits", "count": int(cnt)})
    by_line = trouble.set_index(S.COL_LINE_ID)[unit_col] if not trouble.empty else pd.Series(dtype=str)
    seen = 0
    for f in sorted(findings, key=lambda x: -float(x.get("score", 0))):
        ent = str(f.get("scope", ""))
        if ":" not in ent or ent in ids or seen >= MAX_ENTITY_NODES:
            continue
        svcs = [by_line.get(int(i)) for i in f.get("evidence_line_ids", []) if int(i) in by_line.index]
        svcs = [x for x in svcs if x in ids]
        if not svcs:
            continue
        svc = max(set(svcs), key=svcs.count)
        nodes.append({"id": ent, "kind": "entity", "label": ent if len(ent) <= 24 else ent[:20] + "…",
                      "window": f"{f.get('window_start')} .. {f.get('window_end')}", "score": f.get("score"),
                      "why": (f.get("reasons") or [""])[0][:200], "evidence_line_ids": f.get("evidence_line_ids", [])[:5]})
        ids.add(ent)
        edges.append({"source": ent, "target": svc, "relation": "logged_by", "count": len(svcs)})
        seen += 1
    deg: Dict[str, int] = defaultdict(int)
    for e in edges:
        deg[e["source"]] += 1
        deg[e["target"]] += 1
    for n in nodes:
        n["degree"] = int(deg.get(n["id"], 0))


def run_detective(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    start = time.time()
    ccfg = cfg.get("correlation", {})
    minutes = window_minutes(cfg)

    with open(cfg["paths"]["verified"], "r", encoding="utf-8") as f:
        verified = json.load(f)
    with open(cfg["paths"]["templates"], "r", encoding="utf-8") as f:
        names = {e["event_id"]: e["representative"] for e in json.load(f).get("events", [])}

    incidents = build_incidents_from_findings(verified.get("findings", []), gap_seconds=max(600, 2 * minutes * 60))
    grid = pd.DatetimeIndex(pd.read_parquet(cfg["paths"]["features"], columns=["window"])["window"])
    # only entity-scoped findings point at specific abnormal lines (a 42 s spawn of one VM); a
    # system-wide mix/volume finding cites sample lines of a count, which may be routine traffic
    confirmed = [f for f in verified.get("findings", []) if f.get("verdict") in ("confirmed", "downgraded")
                 and ":" in str(f.get("scope", ""))]
    evidence_ids = {int(i) for f in confirmed for i in f.get("evidence_line_ids", [])}
    trouble = load_trouble(cfg, minutes, evidence_ids)

    # services when the log has several with trouble, else templates
    multi = trouble[S.COL_COMPONENT].nunique() >= 2
    method = "lift_graph" if multi else "template_graph"
    unit_col = "unit"
    trouble[unit_col] = trouble[S.COL_COMPONENT] if multi else "E" + trouble[S.COL_EVENT_ID].astype(int).astype(str)

    edges = learn_precedes_graph(trouble, unit_col, grid, minutes)
    G = nx.DiGraph()
    for e in edges:
        G.add_edge(e["source"], e["target"], **{k: v for k, v in e.items() if k not in ("source", "target")})

    in_inc = pd.Series(False, index=trouble.index)
    for inc in incidents:
        s, e = pd.Timestamp(inc["start"]), pd.Timestamp(inc["end"])
        sub_mask = (trouble[S.COL_TIMESTAMP] >= s) & (trouble[S.COL_TIMESTAMP] < e)
        in_inc |= sub_mask
        cands = rank_root_causes(trouble[sub_mask], unit_col, G, names)
        inc["root_cause_candidates"] = [{"service": c["service"], "score": c["root_cause_score"]} for c in cands[:3]]
    focus = trouble[in_inc] if in_inc.any() else trouble[trouble["severe"]]
    root_causes = rank_root_causes(focus, unit_col, G, names)

    max_tl = int(ccfg.get("max_timeline_events", 150))
    tl = focus.sort_values(["severe", S.COL_TIMESTAMP], ascending=[False, True]).drop_duplicates([unit_col, S.COL_EVENT_ID])
    tl = tl.head(max_tl).sort_values(S.COL_TIMESTAMP)
    timeline = [{
        "timestamp": str(r[S.COL_TIMESTAMP]), "line_id": int(r[S.COL_LINE_ID]), "service": str(r[unit_col]),
        "level": str(r[S.COL_LEVEL]), "event_id": int(r[S.COL_EVENT_ID]),
        "template": names.get(int(r[S.COL_EVENT_ID]), "")[:100], "message": str(r[S.COL_CONTENT])[:160],
    } for _, r in tl.iterrows()]

    counts = trouble.groupby(unit_col).agg(lines=(S.COL_LINE_ID, "size"), severe=("severe", "sum"))
    keep = set(G.nodes) | {r["service"] for r in root_causes[:10]}
    keep = sorted(keep, key=lambda u: -int(counts["lines"].get(u, 0)))[: int(ccfg.get("max_graph_nodes", 45))]
    nodes = [{"id": u, "kind": "service" if multi else "template", "label": u if multi else names.get(int(u[1:]), u)[:64],
              "trouble_lines": int(counts["lines"].get(u, 0)), "severe_lines": int(counts["severe"].get(u, 0))} for u in keep]
    keep_set = set(keep)
    graph_payload = {"method": method, "nodes": nodes,
                     "edges": [e for e in edges if e["source"] in keep_set and e["target"] in keep_set]}
    _enrich_graph(graph_payload, focus, unit_col, multi, names, confirmed, trouble, root_causes)

    correlation_payload = {
        "method": method,
        "incidents": incidents,
        "root_causes": root_causes[:10],
        "timeline": timeline,
        "graph_stats": {"nodes": len(nodes), "edges": len(graph_payload["edges"]), "units_seen": int(trouble[unit_col].nunique()),
                        "horizon_windows": HORIZON_WINDOWS, "min_support": MIN_SUPPORT, "min_lift": MIN_LIFT},
    }
    with open(cfg["paths"]["evidence_graph"], "w", encoding="utf-8") as f:
        json.dump(graph_payload, f, indent=2, default=str)
    with open(cfg["paths"]["correlation"], "w", encoding="utf-8") as f:
        json.dump(correlation_payload, f, indent=2, default=str)

    summary = {
        "agent": "detective",
        "method": method,
        "incidents": len(incidents),
        "root_causes": len(root_causes),
        "top_root_cause": root_causes[0]["service"] if root_causes else "none",
        "graph_nodes": len(nodes),
        "graph_edges": len(graph_payload["edges"]),
        "seconds": round(time.time() - start, 1),
    }
    log.info(f"Done: {summary}")
    return summary


if __name__ == "__main__":
    run_detective()
