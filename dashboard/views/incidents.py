"""Incidents with evidence lines, the learned 'precedes' graph and ranked root causes."""

import math

import plotly.graph_objects as go
import streamlit as st

import core

run = st.session_state["run_path"]
corr = core.jload(run, "correlation.json")
core.page_head("04", "Incidents & root cause", "Confirmed episodes grouped into incidents. The graph is learned from this log: "
               "an arrow A to B means trouble in A is followed by trouble in B more often than chance (lift), seen n times (support).")
if not corr:
    core.missing("correlation.json (no anomaly was confirmed, so correlation did not run)")
    st.stop()

core.h2("Ranked root causes", f'method: {core.esc(corr.get("method", ""))}')
for rc in corr.get("root_causes", [])[:5]:
    st.markdown(f'<div class="next"><div class="i">{rc["rank"]:02d}</div><div><div class="t">{core.esc(rc["service"])} '
                f'<span class="muted">score {rc["root_cause_score"]:.2f} · margin {rc.get("margin", 0):.2f}</span></div>'
                f'<div class="d">{core.esc(rc["rationale"])}</div></div></div>', unsafe_allow_html=True)
    if rc["rank"] == 1:
        core.log_lines(run, rc.get("evidence_line_ids", []), limit=3)

graph = core.jload(run, "evidence_graph.json") or {}
nodes, edges = graph.get("nodes", []), graph.get("edges", [])
core.h2("Evidence graph", f"{len(nodes)} units, {len(edges)} 'precedes' edges")
if nodes:
    pos = {n["id"]: (math.cos(2 * math.pi * i / len(nodes)), math.sin(2 * math.pi * i / len(nodes))) for i, n in enumerate(nodes)}
    top = corr["root_causes"][0]["service"] if corr.get("root_causes") else None
    fig = go.Figure()
    for e in edges:
        if e["source"] in pos and e["target"] in pos:
            (x0, y0), (x1, y1) = pos[e["source"]], pos[e["target"]]
            fig.add_annotation(x=x1, y=y1, ax=x0, ay=y0, xref="x", yref="y", axref="x", ayref="y", showarrow=True,
                               arrowhead=3, arrowsize=1.2, arrowwidth=1 + min(3, e["lift"] / 3), arrowcolor=core.C["faint"],
                               standoff=12, startstandoff=12)
            fig.add_scatter(x=[(x0 + x1) / 2], y=[(y0 + y1) / 2], mode="text", text=[f'lift {e["lift"]:.1f} · n={e["support"]}'],
                            textfont=dict(size=10, color=core.C["muted"]), hoverinfo="skip", showlegend=False)
    fig.add_scatter(x=[pos[n["id"]][0] for n in nodes], y=[pos[n["id"]][1] for n in nodes], mode="markers+text",
                    text=[str(n["label"])[:28] for n in nodes], textposition="top center", showlegend=False,
                    marker=dict(size=[10 + min(30, n.get("trouble_lines", 0) ** 0.5) for n in nodes],
                                color=[core.C["red"] if n["id"] == top else core.C["accent"] for n in nodes]),
                    hovertext=[f'{n["id"]}: {n.get("trouble_lines", 0)} trouble lines' for n in nodes])
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    st.plotly_chart(core.base_layout(fig, height=480), width="stretch")

core.h2("Incidents")
for inc in corr.get("incidents", []):
    cands = ", ".join(f'{c["service"]} ({c["score"]:.2f})' for c in inc.get("root_cause_candidates", []))
    with st.expander(f'{inc["incident_id"]} · {inc["start"]} to {inc["end"]} · {inc.get("type", "")} · score {inc["max_score"]:.2f}'):
        st.markdown(f'Scopes: {core.esc(", ".join(inc["affected_scopes"]))}<br>Likely cause: {core.esc(cands or "n/a")}',
                    unsafe_allow_html=True)
        for r in inc.get("reasons", []):
            st.markdown(f"- {core.esc(r)}")
        core.log_lines(run, inc.get("evidence_line_ids", []))

core.h2("Timeline of trouble")
tl = corr.get("timeline", [])[:80]
st.dataframe([{k: t.get(k) for k in ("timestamp", "line_id", "service", "level", "message")} for t in tl],
             width="stretch", hide_index=True)
