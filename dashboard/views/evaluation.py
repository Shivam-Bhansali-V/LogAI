"""Offline evaluation (labels). Shown only when scripts/evaluate.py has written evaluation.json."""

import streamlit as st

import core

run = st.session_state["run_path"]
ev = core.jload(run, "evaluation.json")
core.page_head("08", "Offline evaluation", "<b>Uses ground-truth labels.</b> Written by <code>scripts/evaluate.py</code>, never by the "
               "live pipeline. LogAI is compared with flagging every error line and with the same alarms at random times (chance).")
if not ev:
    core.note(f"<b>Not evaluated</b> · run <code>python scripts/evaluate.py --run {core.esc(run)}</code> on a labelled dataset")
    st.stop()
keys = ["incident_recall", "early_recall", "median_lead_minutes", "alarm_precision", "false_alarms_per_day",
        "window_precision", "window_recall"]
rows = [{"detector": r["name"], **{k: r.get(k) for k in keys}} for r in ev["rows"]]
rows.append({"detector": "baseline: any error", **{k: ev["baselines"]["any_error"].get(k) for k in keys}})
if ev["chance"].get("rolls"):
    rows.append({"detector": "chance (mean of 10 shifts)", **{k: ev["chance"].get(k) for k in keys}})
core.facts([("Dataset", ev["dataset"], True), ("Labelled incidents", str(len(ev["incidents"])), False),
            ("Horizon / gap", f'{ev["settings"]["horizon"]} / {ev["settings"]["gap"]}', True)])
st.dataframe(rows, width="stretch", hide_index=True)
proof = ev.get("bgl_proof", {})
if proof.get("available"):
    core.h2("BGL proof", "Logistic regression on label-free window features, chronological split")
    core.facts([("ROC-AUC (features)", str(proof["model"]["roc_auc"]), False),
                ("ROC-AUC (any error)", str(proof["any_error_baseline"]["roc_auc"]), False)])
if ev.get("precursor_check"):
    core.h2("Precursor check")
    st.dataframe(ev["precursor_check"], width="stretch", hide_index=True)
for n in ev.get("notes", []):
    core.note(core.esc(n))
