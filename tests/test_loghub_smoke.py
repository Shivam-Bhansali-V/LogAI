"""Every LogHub 2k sample runs end to end with real timestamps and stable line ids."""

import json
from pathlib import Path

import pandas as pd
import pytest

from logpulse.orchestrator.graph import run_pipeline

ROOT = Path(__file__).resolve().parents[1]
FILES = sorted((ROOT / "data/raw/loghub_2k").glob("*_2k.log"))
ALWAYS = ["run_meta.json", "parsed.parquet", "templates.json", "features.parquet", "signals.parquet",
          "candidates.json", "verified.json", "recommendations.json", "verification.json"]


@pytest.mark.slow
@pytest.mark.parametrize("log", FILES, ids=[f.stem for f in FILES])
def test_loghub_sample(log, tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "none")
    state = run_pipeline(dataset_id=f"smoke_{log.stem}", raw_path=str(log), processed_dir=tmp_path)
    meta = json.loads((tmp_path / "run_meta.json").read_text())
    assert meta["time_mode"] == "timestamps"
    parsed = pd.read_parquet(tmp_path / "parsed.parquet", columns=["line_id", "timestamp"])
    assert parsed["line_id"].is_unique
    assert not (parsed["timestamp"].dt.year == 1970).any()
    expected = ALWAYS + (["correlation.json", "evidence_graph.json", "precursors.json", "prediction.json"] if state.has_anomalies else [])
    missing = [f for f in expected if not (tmp_path / f).exists()]
    assert not missing, missing
