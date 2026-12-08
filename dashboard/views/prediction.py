"""Risk score, drivers, precursor table with lead times, trend band."""

import streamlit as st

import core

run = st.session_state["run_path"]
pred = core.jload(run, "prediction.json")
prec = core.jload(run, "precursors.json") or {}
core.page_head("05", "Prediction", "A High / Medium / Low <b>risk score</b> from current anomaly strength, learned precursor "
               "templates and trend. It is a score, not a probability.")
if not pred:
    core.missing("prediction.json")
    st.stop()

level = pred.get("overall_risk_level", "Low")
ttf = pred.get("time_to_failure", {})
left, right = st.columns([1, 1.4], gap="large")
with left:
    st.markdown(f'<div class="fig" style="color:{core.risk_color(level)}">{core.esc(level)}</div>'
                f'<div class="fig-l">score {pred.get("overall_risk_score", 0):.2f} · horizon {pred.get("horizon_minutes")} min</div>',
                unsafe_allow_html=True)
    eta = "n/a" if ttf.get("estimated_minutes") is None else f'{ttf["estimated_minutes"]} min'
    band = "n/a" if ttf.get("band_low_minutes") is None else f'{ttf["band_low_minutes"]} to {ttf["band_high_minutes"]} min'
    core.facts([("Trend", str(ttf.get("trend", "n/a")), True), ("Time to failure", eta, False), ("Band", band, False)])
with right:
    core.h2("Drivers")
    for d in pred.get("drivers", []):
        st.markdown(f'<div class="row"><span class="n">{core.esc(d["feature"])}</span><span class="m">{core.esc(d["why"])}</span>'
                    f'<span class="k">{d["impact"]:.2f}</span></div>', unsafe_allow_html=True)

core.h2("Precursor templates", core.esc(prec.get("note", "")))
if not prec:
    core.missing("precursors.json")
elif not prec.get("enough_history"):
    core.note(f'<b>Not enough history</b> · only {prec.get("incidents_used", 0)} incident(s) in this log, so precursors are indicative only')
if prec.get("precursors"):
    st.dataframe([{"event": f'E{p["event_id"]}', "template": p["template"][:90], "lift": p["lift"], "support": p["support"],
                   "p (Bonferroni)": p["p_value"], "significant": p["significant"],
                   "median lead (min)": p["median_lead_minutes"],
                   "lead range (min)": f'{p["lead_range_minutes"][0]} to {p["lead_range_minutes"][1]}'} for p in prec["precursors"]],
                 width="stretch", hide_index=True)

core.h2("Riskiest services")
st.dataframe(pred.get("service_risks", [])[:10], width="stretch", hide_index=True)
