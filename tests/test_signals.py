"""A1: label-free signals, Doctor episodes and Skeptic verdicts."""

import json

import pandas as pd

from logpulse.config import load_config
from logpulse.detection.signals import EXTREME, SIGNAL_COLUMNS
from logpulse.orchestrator.graph import run_pipeline


def test_signals_and_verdicts_on_hdfs_2k(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "none")
    run = tmp_path / "hdfs"
    run_pipeline(dataset_id="custom_x", raw_path="data/raw/loghub_2k/HDFS_2k.log", processed_dir=run)
    cfg = load_config(processed_dir=run)

    sig = pd.read_parquet(cfg["paths"]["signals"])
    assert list(sig.columns) == SIGNAL_COLUMNS
    assert sig["strength"].between(0, 1).all()
    assert all("line_ids" in json.loads(d) and "why" in json.loads(d) for d in sig["detail"])

    verified = json.loads(cfg["paths"]["verified"].read_text())
    assert verified["summary"]["candidates"] >= 1
    for f in verified["findings"]:
        assert f["verdict"] in ("confirmed", "downgraded", "rejected")
        assert f["signals"] and f["type"]
        assert any(n.startswith(("PASS", "FAIL")) for n in f["skeptic_notes"])
        if max(s["strength"] for s in f["signals"]) >= EXTREME:
            assert f["verdict"] == "confirmed"
        assert all(e.startswith("L") for e in f["evidence"])
