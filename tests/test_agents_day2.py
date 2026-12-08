"""Tests for LangGraph orchestration, Correlation, Prediction, and Advisor fallback."""

from logpulse.agents.advisor_agent import answer_question
from logpulse.config import load_config
from logpulse.orchestrator.graph import export_mermaid, route_after_anomaly, run_pipeline
from logpulse.state import LogPulseState


def test_mermaid_export_and_conditional_routing():
    mermaid = export_mermaid()
    for node in ("ingest", "doctor", "skeptic", "correlate", "predict", "advise", "verify"):
        assert node in mermaid

    assert route_after_anomaly(LogPulseState(has_anomalies=False)) == "advise"
    assert route_after_anomaly(LogPulseState(has_anomalies=True)) == "correlate"


def test_full_5_agent_langgraph_pipeline_and_advisor(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "none")
    state = run_pipeline(dataset_id="hdfs_synthetic", save_to_cache=True)
    assert state.has_anomalies is True
    assert state.confirmed_count + state.downgraded_count >= 1
    assert len(state.root_causes) >= 1
    assert state.risk_level in ("Low", "Medium", "High")
    assert len(state.recommendations) >= 1

    cfg = load_config("hdfs_synthetic", use_dataset_cache=True)
    qa = answer_question("Why is error rate high and what should I do?", cfg=cfg)
    assert qa["fallback_used"] is True
    assert "What happened:" in qa["raw_answer"] and "How urgent:" in qa["raw_answer"]
    v = qa["verification"]
    assert {"claims", "dropped", "confidence_before", "confidence_after", "verified_answer"} <= set(v)
    assert v["dropped"] == 0, v["claims"]  # the rule-based answer only states what its tools returned
    assert cfg["paths"]["verification"].exists()
