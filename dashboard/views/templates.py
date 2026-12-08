"""Template catalogue: count, severity share, example."""

import streamlit as st

import core

run = st.session_state["run_path"]
cat = core.jload(run, "templates.json")
core.page_head("06", "Templates", "Message shapes mined with Drain3 (numbers, ids and addresses masked), merged into events.")
if not cat:
    core.missing("templates.json")
    st.stop()
core.facts([("Lines", f'{cat.get("total_lines", 0):,}', False), ("Templates", str(cat.get("total_templates", 0)), False),
            ("Events", str(len(cat.get("events", []))), False)])
q = st.text_input("Filter", placeholder="text in the template")
rows = [{"event": f'E{e["event_id"]}', "lines": e["line_count"], "severe share": round(e["severe_share"], 3),
         "templates": e["n_templates"], "representative": e["representative"]} for e in cat.get("events", [])]
if q:
    rows = [r for r in rows if q.lower() in r["representative"].lower()]
st.dataframe(sorted(rows, key=lambda r: -r["lines"]), width="stretch", hide_index=True, height=520)
