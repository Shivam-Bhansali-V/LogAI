"""Volume and error rate per window, episodes shaded by verdict, risk band."""

import pandas as pd
import streamlit as st
from plotly.subplots import make_subplots

import core

run = st.session_state["run_path"]
core.page_head("02", "Timeline", "Log volume and error rate per window. Shaded spans are anomaly episodes, coloured by the Skeptic's verdict.")
feat = core.pload(run, "features.parquet", ["window", "n_lines", "severe_rate"])
if feat.empty:
    core.missing("features.parquet")
    st.stop()
pred = core.jload(run, "prediction.json") or {}
risk = pd.DataFrame(pred.get("risk_series", []))

fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.62, 0.38], vertical_spacing=0.06)
fig.add_bar(x=feat["window"], y=feat["n_lines"], name="lines", marker_color=core.C["bar"], row=1, col=1)
fig.add_scatter(x=feat["window"], y=feat["severe_rate"] * feat["n_lines"].max(), name="error rate (scaled)",
                line=dict(color=core.C["red"], width=1.6), row=1, col=1)
for f in (core.jload(run, "verified.json") or {}).get("findings", []):
    fig.add_vrect(x0=f["window_start"], x1=f["window_end"], fillcolor=core.C[core.VERDICT_COLOR.get(f["verdict"], "grey")],
                  opacity=0.18 if f["verdict"] != "rejected" else 0.07, line_width=0)
if not risk.empty:
    risk["window"] = pd.to_datetime(risk["window"])
    fig.add_scatter(x=risk["window"], y=risk["band_high"], line=dict(width=0), showlegend=False, row=2, col=1)
    fig.add_scatter(x=risk["window"], y=risk["band_low"], fill="tonexty", fillcolor="rgba(31,95,139,0.15)",
                    line=dict(width=0), name="band", row=2, col=1)
    fig.add_scatter(x=risk["window"], y=risk["risk_score"], name="risk score",
                    line=dict(color=core.C["accent"], width=2), row=2, col=1)
core.base_layout(fig, height=520)
st.plotly_chart(fig, width="stretch")
core.note("Red: confirmed · amber: downgraded · grey: rejected")
