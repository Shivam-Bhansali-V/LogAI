"""Shared loading, styling and rendering helpers for the LogAI dashboard.

Reads run folders (output/*/, data/cache/*/, data/processed/) through the files in
docs/CONTRACT.md. Every loader returns None/empty when a file is missing so each
view can show "not available in this run" instead of crashing.
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
RUN_PARENTS = [ROOT / "output", ROOT / "data" / "cache"]

# Incident-report palettes: paper page, ink masthead, blue accent, rust highlight.
# Red / amber / green / blue are reserved for status and RCA roles.
THEMES = {
    "Light": {
        "paper": "#F4F2EC", "card": "#FBFAF7", "ink": "#15181C", "text": "#1D2125",
        "line": "#DAD6CC", "line_soft": "#E8E4DB", "muted": "#5F646A", "faint": "#8C9096",
        "accent": "#1F5F8B", "accent2": "#C2410C", "code_bg": "#EAE7DF", "bar": "#CFCBC1",
        "strip0": "#E6E2D8", "strip1": "#EBD6A9", "label_bg": "rgba(244,242,236,0.92)",
        "steps": ["#E5EEE6", "#F3ECDD", "#F3E5DD", "#F1DEDA"], "template": "plotly_white",
        "red": "#B83A2E", "amber": "#C27C0E", "green": "#2E7D4F", "blue": "#2F5F8F", "grey": "#8A8F95",
    },
    "Dark": {
        "paper": "#131518", "card": "#1A1D21", "ink": "#0A0B0D", "text": "#E7E5E0",
        "line": "#2E3238", "line_soft": "#24282D", "muted": "#A5AAB0", "faint": "#787E85",
        "accent": "#6FA8D6", "accent2": "#E8834F", "code_bg": "#23272C", "bar": "#3A3F46",
        "strip0": "#24282D", "strip1": "#5A4A2A", "label_bg": "rgba(19,21,24,0.9)",
        "steps": ["#1E2A22", "#2C2718", "#2E221B", "#33201E"], "template": "plotly_dark",
        "red": "#E0594C", "amber": "#E0A23A", "green": "#4FB07A", "blue": "#6A9BD1", "grey": "#8A8F95",
    },
}
C: Dict[str, Any] = dict(THEMES["Light"])
RISK_COLOR: Dict[str, str] = {}
ROLE_COLOR: Dict[str, str] = {}
ROLE_LABEL = {"root_cause": "Root cause", "propagator": "Propagator", "victim": "Victim", "service": "Service"}


def apply_theme(mode: str) -> None:
    """Swap the palette in place so every page reads the active theme through ``C``."""
    C.clear()
    C.update(THEMES.get(mode, THEMES["Light"]))
    RISK_COLOR.update({"LOW": C["green"], "MEDIUM": C["amber"], "HIGH": C["red"], "CRITICAL": C["red"]})
    ROLE_COLOR.update({"root_cause": C["red"], "propagator": C["amber"], "victim": C["blue"], "service": C["grey"]})


apply_theme("Light")


def css() -> str:
    return f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&family=Source+Serif+4:opsz,wght@8..60,500;8..60,600&display=swap');

html, body, .stApp, .stMarkdown, button, input, textarea, [data-baseweb] {{
    font-family: 'IBM Plex Sans', system-ui, sans-serif; font-feature-settings: "tnum" 1;
}}
.stApp {{ background: {C['paper']}; color: {C['text']}; }}
header[data-testid="stHeader"] {{ background: transparent; pointer-events: none; }}
header[data-testid="stHeader"] * {{ pointer-events: auto; }}
[data-testid="stToolbarActions"], [data-testid="stMainMenu"], [data-testid="stAppDeployButton"], [data-testid="stStatusWidget"] {{ display: none !important; }}
[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapseButton"] button {{
    background: {C['accent2']} !important; color: #FFFFFF !important; border-radius: 6px !important;
    box-shadow: 0 2px 6px rgba(0,0,0,0.22);
}}
section[data-testid="stSidebar"] {{ background: {C['card']}; border-right: 1px solid {C['line']}; min-width: 290px; }}
.block-container {{ padding-top: 2.6rem !important; padding-bottom: 2rem; max-width: 1240px; }}
.stMarkdown p, .stMarkdown li {{ font-size: 14px; line-height: 1.6; color: {C['text']}; }}
.stMarkdown code {{ font-family:'IBM Plex Mono', monospace; font-size:12.5px; color:{C['accent']}; background:{C['code_bg']}; border-radius:3px; padding:1px 4px; }}
[data-testid="stWidgetLabel"] p {{ font-size: 12px !important; color: {C['muted']} !important; font-weight: 500 !important; }}

/* Masthead: ink band holding brand, page links and dataset switch (sidebar-safe width) */
[data-testid="stMain"], .stMain {{ overflow-x: hidden; }}
.st-key-mast {{
    background: {C['ink']}; width: 100% !important; max-width: 100% !important;
    padding: 16px 24px 0 !important; margin: 0 !important; border-radius: 6px;
    border-bottom: 3px solid {C['accent2']}; box-sizing: border-box;
}}
.st-key-mast [data-testid="stPageLink"] a {{ white-space: nowrap; }}
.st-key-mast .stButton > button p {{ white-space: nowrap; }}
.st-key-mast [data-testid="stWidgetLabel"] {{ display: none; }}
.st-key-mast .brand {{ font-family:'Source Serif 4', Georgia, serif; font-size: 22px; font-weight: 600; color: #F4F2EC; letter-spacing:-0.01em; }}
.st-key-mast .brand span {{ font-family:'IBM Plex Sans', sans-serif; font-size: 12.5px; font-weight: 400; color: #9AA0A6; margin-left: 10px; letter-spacing: 0; }}
.st-key-mast [data-testid="stPageLink"] a {{ padding: 8px 0 12px; border-radius: 0; background: transparent !important; border-bottom: 2px solid transparent; }}
.st-key-mast [data-testid="stPageLink"] a span, .st-key-mast [data-testid="stPageLink"] a p {{ color: #B9BEC4 !important; font-size: 13.5px; font-weight: 500; }}
.st-key-mast [data-testid="stPageLink"] a:hover span, .st-key-mast [data-testid="stPageLink"] a:hover p {{ color: #FFFFFF !important; }}
.st-key-mast button[aria-checked] {{ background: transparent !important; color: #AEB4BA !important; border-color: #3A3F46 !important; }}
.st-key-mast button[aria-checked] p {{ font-size: 13px; }}
.st-key-mast button[aria-checked="true"] {{ background: #F4F2EC !important; color: #15181C !important; border-color: #F4F2EC !important; }}
.st-key-mast button[aria-checked="true"] p {{ color: #15181C !important; font-weight: 600; }}
.st-key-mast .stButton button {{ background: {C['accent2']} !important; color: #FFFFFF !important; border: 1px solid {C['accent2']} !important; }}
.st-key-mast .stButton button p {{ color: #FFFFFF !important; font-weight: 600; }}
.st-key-mast .stButton button:hover {{ filter: brightness(1.08); }}
[data-testid="stPageLink"] a p {{ font-weight: 600; }}

/* Page head */
.pg-head {{ display:grid; grid-template-columns: 64px 1fr; gap: 0 18px; margin: 34px 0 6px; }}
.pg-num {{ font-family:'IBM Plex Mono', monospace; font-size: 13px; font-weight:500; color: {C['accent2']}; padding-top: 12px; border-top: 3px solid {C['accent2']}; }}
.pg-title {{ border-top: 1px solid {C['line']}; padding-top: 6px; }}
.pg-title h1 {{ font-family:'Source Serif 4', Georgia, serif; font-size: 38px; font-weight: 600; line-height:1.15; margin:0; padding:0; color:{C['text']}; letter-spacing:-0.015em; }}
.pg-lede {{ font-size: 16px; line-height: 1.6; color: {C['muted']}; margin-top: 10px; max-width: 760px; }}
.pg-lede b {{ color: {C['text']}; font-weight: 600; }}

.h2 {{ font-family:'Source Serif 4', Georgia, serif; font-size: 21px; font-weight: 600; color:{C['text']}; margin: 36px 0 4px; }}
.h2::before {{ content:''; display:inline-block; width:14px; height:3px; background:{C['accent']}; vertical-align: 6px; margin-right: 10px; }}
.h2-sub {{ font-size: 13px; color:{C['faint']}; margin: 0 0 12px; }}
.note {{ font-size: 12.5px; color:{C['faint']}; margin: 4px 0 12px; }}
.note b {{ color:{C['amber']}; font-weight:600; }}
.muted {{ font-size: 13px; color:{C['muted']}; }}
.dot {{ display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:7px; vertical-align:1px; }}

/* Facts column: stacked figures with hairlines */
.facts {{ border-top: 1px solid {C['line']}; }}
.fact {{ padding: 12px 0; border-bottom: 1px solid {C['line_soft']}; display:flex; justify-content:space-between; align-items:baseline; gap:12px; }}
.fact .l {{ font-size: 13px; color:{C['muted']}; }}
.fact .v {{ font-size: 22px; font-weight: 500; color:{C['text']}; text-align:right; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
.fact .v.mono {{ font-family:'IBM Plex Mono', monospace; font-size: 15px; }}
.fig {{ font-size: 56px; font-weight: 500; line-height: 1; color:{C['text']}; letter-spacing:-0.02em; }}
.fig-l {{ font-size: 13px; color:{C['muted']}; margin-top: 6px; }}

/* Lists */
.rows {{ border-top: 1px solid {C['line']}; }}
.row {{ display:flex; align-items:center; gap:10px; padding: 9px 0; border-bottom: 1px solid {C['line_soft']}; font-size: 13px; }}
.row .n {{ font-family:'IBM Plex Mono', monospace; font-size: 12.5px; color:{C['text']}; flex:1; min-width:0; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
.row .m {{ color:{C['muted']}; white-space:nowrap; }}
.row .k {{ color:{C['faint']}; min-width: 76px; text-align:right; white-space:nowrap; }}
.next {{ display:grid; grid-template-columns: 34px 1fr; gap: 0 10px; padding: 12px 0; border-bottom:1px solid {C['line_soft']}; }}
.next .i {{ font-family:'IBM Plex Mono', monospace; color:{C['faint']}; font-size: 13px; padding-top: 2px; }}
.next .t {{ font-weight: 600; font-size: 14.5px; color:{C['text']}; }}
.next .d {{ font-size: 13px; color:{C['muted']}; margin-top: 2px; }}
.log {{ font-family:'IBM Plex Mono', monospace; font-size:12px; color:{C['text']}; background:{C['card']};
    border-left: 2px solid var(--lc, {C['red']}); padding:6px 10px; margin:6px 0; white-space:pre-wrap; word-break:break-word; }}
.quote {{ font-family:'Source Serif 4', Georgia, serif; font-size: 26px; line-height: 1.4; color:{C['text']}; border-left: 3px solid {C['accent']}; padding: 4px 0 4px 22px; max-width: 920px; }}
.why {{ font-size: 15px; line-height: 1.75; color:{C['text']}; max-width: 860px; }}
.act {{ display:grid; grid-template-columns: 54px 1fr 170px; gap: 0 18px; padding: 18px 0; border-bottom: 1px solid {C['line_soft']}; align-items:start; }}
.act .i {{ font-family:'Source Serif 4', Georgia, serif; font-size: 30px; color:{C['faint']}; line-height:1; }}
.act .t {{ font-size: 15px; line-height:1.55; color:{C['text']}; }}
.act .p {{ font-size: 12px; font-weight:600; letter-spacing:.04em; margin-bottom: 4px; }}
.act .c {{ font-size: 12.5px; color:{C['muted']}; }}
.bar {{ height: 4px; background:{C['line_soft']}; margin: 6px 0 8px; }}
.bar i {{ display:block; height:100%; background:{C['accent']}; }}

/* Widgets */
.stButton > button {{ border-radius: 3px; border: 1px solid {C['line']}; background: {C['card']}; color: {C['text']}; font-weight: 500; font-size: 13px; box-shadow:none; }}
.stButton > button:hover {{ border-color: {C['accent']}; color: {C['accent']}; }}
div[data-testid="stExpander"] details {{ border: none; border-bottom: 1px solid {C['line']}; border-radius: 0; background: transparent; }}
div[data-testid="stExpander"] summary {{ padding-left: 0; }}
div[data-testid="stChatMessage"] {{ background: transparent; padding: 12px 0; border-bottom: 1px solid {C['line_soft']}; border-radius: 0; }}

.foot {{ display:flex; justify-content:space-between; gap:16px; flex-wrap:wrap; margin-top:56px; padding-top:12px; border-top:1px solid {C['line']}; font-size:12px; color:{C['faint']}; }}
.foot .ok {{ color:{C['green']}; }}
.foot .fb {{ color:{C['amber']}; }}
@media (max-width: 760px) {{
    .pg-head {{ grid-template-columns: 1fr; }}
    .pg-num {{ border-top: none; padding-top: 0; }}
    .pg-title h1 {{ font-size: 30px; }}
    .act {{ grid-template-columns: 40px 1fr; }}
    .act > div:last-child {{ grid-column: 2; margin-top: 8px; }}
}}
</style>
"""


def esc(value: Any) -> str:
    return html.escape(str(value))


def severity_band(score: float) -> Tuple[str, str]:
    if score >= 80:
        return "Critical", C["red"]
    if score >= 60:
        return "High", C["red"]
    if score >= 40:
        return "Medium", C["amber"]
    return "Low", C["grey"]


def dot(color: str) -> str:
    return f'<span class="dot" style="background:{color}"></span>'


def page_head(num: str, title: str, lede: str) -> None:
    st.markdown(
        f'<div class="pg-head"><div class="pg-num">{esc(num)}</div>'
        f'<div class="pg-title"><h1>{esc(title)}</h1><div class="pg-lede">{lede}</div></div></div>',
        unsafe_allow_html=True,
    )


def h2(title: str, sub: str = "") -> None:
    st.markdown(f'<div class="h2">{esc(title)}</div>' + (f'<div class="h2-sub">{sub}</div>' if sub else ""),
                unsafe_allow_html=True)


def note(text: str) -> None:
    st.markdown(f'<div class="note">{text}</div>', unsafe_allow_html=True)


def fallback_note(file: str, what: str) -> None:
    note(f"<b>Fallback</b> · {esc(file)} is not merged yet, so {what}")


def facts(items: List[Tuple[str, str, bool]]) -> None:
    """Stacked label/value rows. Each item is (label, value, monospace)."""
    st.markdown(
        '<div class="facts">'
        + "".join(f'<div class="fact"><span class="l">{esc(l)}</span>'
                  f'<span class="v{" mono" if mono else ""}" title="{esc(v)}">{esc(v)}</span></div>' for l, v, mono in items)
        + "</div>",
        unsafe_allow_html=True,
    )


def base_layout(fig: go.Figure, height: int = 360, **kw: Any) -> go.Figure:
    layout: Dict[str, Any] = dict(
        template=C["template"],
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="IBM Plex Sans, sans-serif", color=C["muted"], size=12),
        margin=dict(l=4, r=4, t=28, b=4),
        height=height,
        hoverlabel=dict(bgcolor=C["card"], bordercolor=C["line"], font=dict(family="IBM Plex Sans", size=12, color=C["text"])),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0, bgcolor="rgba(0,0,0,0)",
                    font=dict(color=C["muted"], size=12)),
    )
    layout.update(kw)
    fig.update_layout(**layout)
    return fig


# ---------------------------------------------------------------------------
# Run folders
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False, ttl=15)
def list_runs() -> Dict[str, Path]:
    runs: Dict[str, Path] = {}
    cands = [p for parent in RUN_PARENTS if parent.exists() for p in parent.iterdir() if p.is_dir()]
    cands.append(ROOT / "data" / "processed")
    for p in sorted(cands, key=lambda p: -(p / "run_meta.json").stat().st_mtime if (p / "run_meta.json").exists() else 0):
        if (p / "parsed.parquet").exists() and (p / "run_meta.json").exists():
            runs[f"{p.parent.name}/{p.name}"] = p
    return runs


def _mtime(p: Path) -> float:
    return p.stat().st_mtime if p.exists() else -1.0


@st.cache_data(show_spinner=False, max_entries=64)
def _read_json(path: str, _m: float) -> Optional[Any]:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return None


@st.cache_data(show_spinner=False, max_entries=16)
def _read_parquet(path: str, cols: Optional[Tuple[str, ...]], _m: float) -> pd.DataFrame:
    try:
        return pd.read_parquet(path, columns=list(cols) if cols else None)
    except Exception:
        return pd.DataFrame()


def jload(run: Path, name: str) -> Optional[Any]:
    p = run / name
    return _read_json(str(p), _mtime(p)) if p.exists() else None


def pload(run: Path, name: str, cols: Optional[List[str]] = None) -> pd.DataFrame:
    p = run / name
    return _read_parquet(str(p), tuple(cols) if cols else None, _mtime(p)) if p.exists() else pd.DataFrame()


@st.cache_data(show_spinner=False, max_entries=256)
def _lines(path: str, ids: Tuple[int, ...], _m: float) -> pd.DataFrame:
    import pyarrow.parquet as pq
    cols = ["line_id", "timestamp", "component", "level", "content"]
    return pq.read_table(path, columns=cols, filters=[("line_id", "in", list(ids))]).to_pandas()


def lines(run: Path, ids: List[int]) -> pd.DataFrame:
    ids = tuple(sorted({int(i) for i in ids})[:40])
    p = run / "parsed.parquet"
    if not ids or not p.exists():
        return pd.DataFrame()
    return _lines(str(p), ids, _mtime(p))


def missing(name: str) -> None:
    note(f"<b>Not available in this run</b> · {esc(name)} was not written")


def log_lines(run: Path, ids: List[int], limit: int = 8) -> None:
    df = lines(run, ids[:limit])
    if df.empty:
        return
    out = []
    for r in df.itertuples(index=False):
        col = C["red"] if str(r.level) in ("ERROR", "FATAL", "SEVERE", "CRITICAL") else C["accent"]
        out.append(f'<div class="log" style="--lc:{col}">L{int(r.line_id)} · {esc(r.timestamp)} · '
                   f'{esc(r.component)} · {esc(r.level)}\n{esc(str(r.content)[:300])}</div>')
    st.markdown("".join(out), unsafe_allow_html=True)  # one element instead of one per line


def risk_color(level: str) -> str:
    return {"High": C["red"], "Medium": C["amber"], "Low": C["green"]}.get(str(level), C["grey"])


VERDICT_COLOR = {"confirmed": "red", "downgraded": "amber", "rejected": "grey"}
