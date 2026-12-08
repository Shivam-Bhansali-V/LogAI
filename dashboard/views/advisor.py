"""Recommendations with cited line ids, a question box, the tool trace and the Verifier result."""

import streamlit as st

import core

run = st.session_state["run_path"]
recs = core.jload(run, "recommendations.json") or {}
core.page_head("07", "Advisor", core.esc(recs.get("executive_summary", "No recommendations in this run.")))

plain = recs.get("plain_explanation", [])
if plain:
    core.h2("In plain words")
    st.markdown("".join(f'<div class="next"><div class="i">{i:02d}</div><div><div class="t">{core.esc(s["heading"])}</div>'
                        f'<div class="why">{core.esc(s["text"])}</div></div></div>' for i, s in enumerate(plain, 1)),
                unsafe_allow_html=True)
    core.h2("Recommended actions")

for i, r in enumerate(recs.get("recommendations", []), 1):
    color = core.risk_color(r.get("priority", "Low"))
    cites = ", ".join(f"L{x}" for x in r.get("cited_line_ids", []))
    st.markdown(
        f'<div class="act"><div class="i">{i:02d}</div><div><div class="p" style="color:{color}">'
        f'{core.esc(r["priority"]).upper()} · {core.esc(r["playbook_id"])}</div>'
        f'<div class="t"><b>{core.esc(r["title"])}</b>. {core.esc(r["action"])}</div>'
        f'<div class="c">{core.esc(r["expected_impact"])}</div></div>'
        f'<div><div class="c">confidence {r["confidence"]:.2f}</div>'
        f'<div class="bar"><i style="width:{int(r["confidence"] * 100)}%"></i></div><div class="c">{core.esc(cites)}</div></div></div>',
        unsafe_allow_html=True)
    if i == 1:
        core.log_lines(run, r.get("cited_line_ids", []), limit=4)

core.h2("Ask about this run", "Answers use read-only tools. A plain-code Verifier drops any sentence it cannot back up.")
q = st.text_input("Question", placeholder="Why is the risk high and what should I do first?")
if q:
    from logpulse.agents.advisor_agent import answer_question
    from logpulse.config import load_config

    with st.spinner("Checking the run…"):
        res = answer_question(q, cfg=load_config(processed_dir=run))
    st.markdown(res["answer"])
    v = res.get("verification", {})
    core.note(f'{core.esc(res["provider"])} · {len(v.get("claims", []))} claims checked · {v.get("dropped", 0)} dropped · '
              f'confidence {v.get("confidence_before")} to {v.get("confidence_after")}')
    with st.expander("Tool trace and claims"):
        st.json({"tool_calls": res.get("tool_calls", []), "claims": v.get("claims", [])})
else:
    v = core.jload(run, "verification.json")
    if v:
        core.note(f'Last verification: {len(v.get("claims", []))} claims · {v.get("dropped", 0)} dropped · '
                  f'confidence {v.get("confidence_before")} to {v.get("confidence_after")}')
