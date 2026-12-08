"""Signal-agreement strip and the Skeptic's PASS/FAIL notes per candidate."""

import plotly.graph_objects as go
import streamlit as st

import core

run = st.session_state["run_path"]
core.page_head("03", "Signals", "Five label-free signals, one row each. A window lights up when the signal fired; darker means "
               "stronger. One extreme signal (0.9 or more) can confirm an episode on its own.")
sig = core.pload(run, "signals.parquet", ["window_start", "signal", "strength"])
if sig.empty:
    core.missing("signals.parquet")
else:
    grid = sig.groupby(["signal", "window_start"])["strength"].max().unstack(fill_value=0)
    fig = go.Figure(go.Heatmap(z=grid.values, x=grid.columns, y=grid.index, zmin=0, zmax=1, showscale=False,
                               colorscale=[[0, core.C["strip0"]], [0.5, core.C["amber"]], [1, core.C["red"]]]))
    st.plotly_chart(core.base_layout(fig, height=80 + 36 * len(grid)), width="stretch")

core.h2("Skeptic audit", "Every candidate with the checks it passed or failed")
for f in (core.jload(run, "verified.json") or {}).get("findings", [])[:15]:
    color = core.C[core.VERDICT_COLOR.get(f["verdict"], "grey")]
    with st.expander(f'{f["verdict"].upper()} · {f.get("type", "")} · {f["window_start"]} · score {f["score"]:.2f} · {f["scope"]}'):
        notes = []
        for n in f.get("skeptic_notes", []):
            c = core.C["green"] if n.startswith("PASS") else core.C["red"] if n.startswith("FAIL") else core.C["muted"]
            notes.append(f'<div class="row"><span class="n" style="color:{c}">{core.esc(n)}</span></div>')
        st.markdown("".join(notes), unsafe_allow_html=True)
        for s in f.get("signals", []):
            st.markdown(f'{core.dot(color)}<code>{core.esc(s["signal"])}</code> strength {s["strength"]:.2f}: {core.esc(s["why"])}',
                        unsafe_allow_html=True)
        core.log_lines(run, f.get("evidence_line_ids", []), limit=4)
