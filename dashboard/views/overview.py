"""Run overview: file, time mode, window, size, risk and verdict counts."""

import streamlit as st

import core

run = st.session_state["run_path"]
meta = core.jload(run, "run_meta.json") or {}
eda = core.jload(run, "eda_summary.json") or {}
ver = (core.jload(run, "verified.json") or {}).get("summary", {})
pred = core.jload(run, "prediction.json") or {}
recs = core.jload(run, "recommendations.json") or {}

level = pred.get("overall_risk_level", "n/a")
core.page_head("01", "Overview", core.esc(recs.get("executive_summary", "No Advisor summary in this run.")))
if meta.get("time_mode") == "sequence":
    core.note("<b>Sequence mode</b> · this file has no timestamps, so times are record positions, not clock time")

left, right = st.columns([1, 1.4], gap="large")
with left:
    st.markdown(f'<div class="fig" style="color:{core.risk_color(level)}">{core.esc(level)}</div>'
                f'<div class="fig-l">risk score {pred.get("overall_risk_score", 0):.2f} (a score, not a probability)</div>',
                unsafe_allow_html=True)
    core.h2("Verdicts")
    core.facts([("Candidates", str(ver.get("candidates", 0)), False), ("Confirmed", str(ver.get("confirmed", 0)), False),
                ("Downgraded", str(ver.get("downgraded", 0)), False), ("Rejected", str(ver.get("rejected", 0)), False)])
with right:
    core.h2("This run")
    src = str(meta.get("source", "")).replace("\\", "/").split("/")[-1]
    core.facts([
        ("File", src or "n/a", True),
        ("Adapter", str(meta.get("adapter", "n/a")), True),
        ("Time mode", str(meta.get("time_mode", "n/a")), True),
        ("Window", f'{meta.get("window_minutes", "?")} min x {meta.get("n_windows", "?")}', False),
        ("Lines", f'{eda.get("total_lines", 0):,}', False),
        ("Templates / events", f'{eda.get("n_templates", 0)} / {eda.get("n_events", 0)}', False),
        ("Span", f'{eda.get("first_timestamp", "")} to {eda.get("last_timestamp", "")}', True),
    ])
