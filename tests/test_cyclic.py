"""Cyclic orchestration: router policy, guardrails, and an offline end-to-end run on OpenStack."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from logpulse.cyclic import router as R
from logpulse.cyclic.casefile import (
    ANOMALY, CHALLENGED, HYPOTHESIS, NEW, REJECTED, REOPENED, REQ_RESCAN, VERIFIED, Appeal, Budget, CaseFile, Claim, Dispute,
)
from logpulse.cyclic.guardrails import mask_pii
from logpulse.cyclic.llm import disable_llm

ROOT = Path(__file__).resolve().parents[1]


def _case(**kw) -> CaseFile:
    return CaseFile(run_id="t", dataset_id="t", raw_path="x", processed_dir="x", replay_cutoffs=["2017-01-01"], **kw)


def _claim(cid: str, kind=ANOMALY, author="sentinel", status=NEW) -> Claim:
    return Claim(id=cid, kind=kind, author=author, status=status)


def test_decision_policy_blocks_invalid_transition():
    case = _case()
    case.add_claim(_claim("A-1"))
    assert case.set_status("A-1", VERIFIED, "skeptic")
    assert not case.set_status("A-1", NEW, "sentinel")          # verified -> new is not a valid verdict transition
    assert case.claims["A-1"].status == VERIFIED
    assert any(not g.passed and g.guardrail == "decision_policy" for g in case.guardrails)


def test_router_priority_order():
    case = _case()
    case.add_claim(_claim("A-1", status=CHALLENGED))
    case.add_claim(_claim("A-2"))
    case.disputes.append(Dispute(id="D-1", anomaly_claim="A-1", forecast_claim="F-1", scope="s", window="w"))
    case.post(REQ_RESCAN, "investigator", "sentinel", "H-1")
    assert R.decide(case)[0] == "sentinel" and R.decide(case)[1]["type"] == "request"       # 1. requests
    case.requests[0].status = "done"
    assert R.decide(case)[1]["type"] == "dispute"                                          # 2. disputes
    case.disputes[0].stage = "resolved"
    agent, focus, _ = R.decide(case)
    assert agent == "skeptic" and focus["ids"] == ["A-2"]                                  # 3. new claims
    case.claims["A-2"].status = VERIFIED
    agent, focus, _ = R.decide(case)
    assert agent == "sentinel" and focus["ids"] == ["A-1"]                                 # 4. challenged -> author
    case.claims["A-1"].status = VERIFIED
    case.add_claim(_claim("H-1", HYPOTHESIS, "investigator", REOPENED))
    assert R.decide(case)[0] == "investigator"                                             # 5. reopened -> author
    case.claims["H-1"].status = VERIFIED
    assert R.decide(case)[0] == "precursor"                                                # 6b. incidents changed
    from logpulse.cyclic.agents import precursor
    case.precursor_basis = precursor.basis(case)
    assert R.decide(case)[0] == "commander"                                                # nothing open
    case.report_ready = True
    assert R.decide(case)[0] == "advisor"                                                  # brief before the gate
    case.advice_ready = True
    assert R.decide(case)[0] == "human"


def test_router_appeals_and_stop_guards():
    case = _case()
    case.add_claim(_claim("A-1", status=REJECTED))
    assert R.decide(case)[0] == "sentinel"                       # author may appeal once
    case.claims["A-1"].appeal_considered = True
    case.appeals.append(Appeal(id="AP-1", claim_id="A-1", author="sentinel"))
    assert R.decide(case) [1]["type"] == "appeals"
    case.round = 999
    agent, focus, reason = R.decide(case)
    assert agent == "commander" and focus.get("forced") and "round limit" in reason
    case.report_ready = True
    assert R.decide(case)[0] == R.END


def test_pii_masking():
    txt = "user bob@corp.com from 10.0.0.5 password=hunter2 key gsk_ABCDEFGHIJKLMNOPQRSTUVWX project 54fadb412c4e40cdbaed9335e4c35a9e"
    out, n = mask_pii(txt)
    for secret in ("bob@corp.com", "10.0.0.5", "hunter2", "gsk_ABCD", "54fadb412c4e40cdbaed9335e4c35a9e"):
        assert secret not in out
    assert n >= 5


@pytest.mark.skipif(not (ROOT / "data/raw/loghub_2k/OpenStack_2k.log").exists(), reason="OpenStack 2k sample missing")
def test_end_to_end_offline(tmp_path):
    from logpulse.cyclic.graph import run_case

    disable_llm(True)
    try:
        case = run_case("openstack_2k", replay=[0.6, 1.0], human="reject-once", budget=Budget(max_rounds=60),
                        out_dir=tmp_path, progress=None)
    finally:
        disable_llm(False)
    assert case.report_ready and (case.done or case.stop_reason)
    assert (tmp_path / "incident_report.md").exists() and (tmp_path / "graph.mmd").exists()
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["back_edges"]["8 Reality -> Forecaster -> Skeptic (replay windows, scored forecasts)"] >= 1
    # every step went through the router: agents never follow one another without a router decision
    assert all(t.reason for t in case.trace[1:])
    # no invalid status transition slipped through
    blocked = [g for g in case.guardrails if g.guardrail == "decision_policy" and not g.passed]
    assert not blocked, blocked[:3]
    # every cited line in the report exists
    rep_ids = {i for r in case.report["recommendations"] for i in r["cited_line_ids"]}
    assert case.report["integrity_ok"] or not rep_ids
