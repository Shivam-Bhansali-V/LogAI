"""LogAI incident dashboard. Run from the repository root:

    streamlit run dashboard/app.py

Masthead (brand, run picker, theme, page links), a sidebar to analyse a new file,
and one page per view in dashboard/views/.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import streamlit as st

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))

import core  # noqa: E402

st.session_state.setdefault("mode", "Light")
MODE = st.session_state["mode"]
core.apply_theme(MODE)
try:
    from streamlit import config as _cfg

    _cfg.set_option("theme.base", MODE.lower())
    _cfg.set_option("theme.primaryColor", core.C["accent"])
    _cfg.set_option("theme.backgroundColor", core.C["paper"])
    _cfg.set_option("theme.secondaryBackgroundColor", core.C["card"])
    _cfg.set_option("theme.textColor", core.C["text"])
except Exception:
    pass

st.set_page_config(page_title="LogAI", page_icon="◉", layout="wide")
st.markdown(core.css(), unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### Analyse a log file")
    st.caption("Any text or JSON-lines log. It runs the full pipeline offline and opens as a new run.")
    up = st.file_uploader("Log file", type=None, key="upload")
    max_lines = st.number_input("Max lines", 1000, 300000, 100000, step=10000)
    if up is not None and st.button("Analyse", width="stretch"):
        os.environ.setdefault("LLM_PROVIDER", "none")
        name = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in Path(up.name).stem)
        out = core.ROOT / "output" / f"upload_{name}"
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / up.name
            src.write_bytes(up.getvalue())
            with st.spinner(f"Analysing {up.name}…"):
                try:
                    from logpulse.orchestrator import graph

                    load = graph.load_config

                    def capped(*a, **k):
                        cfg = load(*a, **k)
                        cfg["reader"]["max_lines"] = int(max_lines)
                        return cfg

                    graph.load_config = capped
                    try:
                        graph.run_pipeline(dataset_id=f"upload_{name}", raw_path=str(src), save_to_cache=False, processed_dir=out)
                    finally:
                        graph.load_config = load
                    st.session_state["run"] = f"output/upload_{name}"
                    st.cache_data.clear()
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not analyse {up.name}: {exc}")

runs = core.list_runs()
V = HERE / "views"
PAGES = [
    st.Page(str(V / "overview.py"), title="Overview", url_path="overview", default=True),
    st.Page(str(V / "timeline.py"), title="Timeline", url_path="timeline"),
    st.Page(str(V / "signals.py"), title="Signals", url_path="signals"),
    st.Page(str(V / "incidents.py"), title="Incidents & cause", url_path="incidents"),
    st.Page(str(V / "prediction.py"), title="Prediction", url_path="prediction"),
    st.Page(str(V / "templates.py"), title="Templates", url_path="templates"),
    st.Page(str(V / "advisor.py"), title="Advisor", url_path="advisor"),
    st.Page(str(V / "evaluation.py"), title="Offline evaluation", url_path="evaluation"),
]
nav = st.navigation(PAGES, position="hidden")

if st.session_state.get("_theme_applied") != MODE:
    st.session_state["_theme_applied"] = MODE
    st.rerun()


def _keep(widget_key: str, state_key: str) -> None:
    if st.session_state.get(widget_key):
        st.session_state[state_key] = st.session_state[widget_key]


with st.container(key="mast"):
    left, right = st.columns([1.1, 2.4], vertical_alignment="center")
    with left:
        st.markdown('<div class="brand">LogAI<span>Predictive incident intelligence</span></div>', unsafe_allow_html=True)
    with right:
        c1, c2 = st.columns([2.2, 1], vertical_alignment="center")
        with c1:
            names = list(runs) or ["(no runs yet)"]
            if st.session_state.get("run") not in names:
                st.session_state["run"] = names[0]
            st.selectbox("Run", names, key="run", label_visibility="collapsed")
        with c2:
            st.segmented_control("Theme", list(core.THEMES), default=MODE, key="mode_w",
                                 label_visibility="collapsed", on_change=_keep, args=("mode_w", "mode"))
    cols = st.columns([1, 1, 1, 1.5, 1.1, 1.1, 1, 1.6])
    for i, (col, page) in enumerate(zip(cols, PAGES)):
        with col, st.container(key=f"nav_{i}"):
            st.page_link(page, label=page.title)

_active = next((i for i, p in enumerate(PAGES) if p.title == nav.title), 0)
st.markdown(f'<style>.st-key-nav_{_active} a {{ border-bottom-color: {core.C["accent2"]} !important; }}'
            f'.st-key-mast .st-key-nav_{_active} a p {{ color: #FFFFFF !important; }}</style>', unsafe_allow_html=True)

st.session_state["run_path"] = runs.get(st.session_state["run"])
if st.session_state["run_path"] is None:
    core.note("<b>No run folders found</b> · run <code>python scripts/run_pipeline.py --input input --output output</code> or upload a file in the sidebar")
else:
    nav.run()

st.markdown('<div class="foot"><div>Labels are used only on the Offline evaluation page.</div>'
            '<div>LogAI</div></div>', unsafe_allow_html=True)
