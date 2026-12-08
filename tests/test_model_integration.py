"""Exercise the prepared-run contract on the tracked BlueGene/L sample."""

import json

import pytest

from logpulse.agents.ingestion_agent import run_ingestion_agent
from logpulse.config import load_config
from logpulse.model_integration import run_models


def test_missing_ingestion_outputs(tmp_path):
    cfg = load_config("bgl_2k", processed_dir=tmp_path)
    with pytest.raises(FileNotFoundError, match="eda_summary.json"):
        run_models(cfg)
    assert not cfg["paths"]["candidates"].exists()


def test_integrated_bgl_sample(tmp_path):
    cfg = load_config("bgl_2k", processed_dir=tmp_path)
    run_ingestion_agent(cfg)
    result = run_models(cfg)

    def artifact(name):
        return json.loads(cfg["paths"][name].read_text(encoding="utf-8"))

    assert set(result) == {"detection", "correlation", "prediction"}
    assert len(artifact("candidates")) == len(artifact("verified")["findings"])
    assert isinstance(artifact("correlation")["incidents"], list)
    forecast = artifact("prediction")
    assert forecast["overall_risk_score"] == result["prediction"]["overall_risk_score"]
    assert 0 <= forecast["overall_risk_score"] <= 1
