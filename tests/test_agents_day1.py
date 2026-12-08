"""Tests for Agent 1 (Ingestion/Parsing/Features) and Agent 2 (Anomaly Detection)."""

from pathlib import Path

from logpulse.agents.anomaly_agent import run_anomaly_agent
from logpulse.agents.ingestion_agent import run_ingestion_agent
from logpulse.config import load_config


def test_ingestion_and_anomaly_agents_on_synthetic_hdfs(tmp_path):
    cfg = load_config("hdfs_synthetic", use_dataset_cache=False)
    proc = tmp_path / "processed"
    proc.mkdir(parents=True, exist_ok=True)
    for k, v in list(cfg["paths"].items()):
        if isinstance(v, Path) and v.parent.name == "processed":
            cfg["paths"][k] = proc / v.name
    cfg["paths"]["processed_dir"] = proc
    cfg["reader"]["max_lines"] = 6000

    ing = run_ingestion_agent(cfg)
    assert ing["reader"]["rows_parsed"] == 6000
    assert cfg["paths"]["drain_state"].exists()

    anom = run_anomaly_agent(cfg)
    assert anom["doctor"]["candidates"] >= 1
    assert "validation" not in anom  # labels are scored only by scripts/evaluate.py
