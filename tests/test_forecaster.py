"""A3: precursor test (lift, binomial + Bonferroni, lead time) and risk score on the pipeline."""

import json

import numpy as np
import pandas as pd

from logpulse.config import load_config
from logpulse.orchestrator.graph import run_pipeline
from logpulse.prediction.forecaster import find_precursors


def test_planted_precursor_is_found():
    rng = np.random.default_rng(0)
    grid = pd.date_range("2024-01-01", periods=300, freq="5min")
    starts = [grid[i] for i in range(20, 300, 25)]
    in_inc = np.zeros(len(grid), dtype=bool)
    rows = []
    for s in starts:
        p = grid.get_loc(s)
        in_inc[p : p + 2] = True
        rows.append((grid[p - 2], 7))  # precursor 10 min before every incident
    for w in grid:
        for e in rng.choice([1, 2, 3, 4], size=2, replace=False):
            rows.append((w, int(e)))
    occ = pd.DataFrame(rows, columns=["window", "event_id"]).drop_duplicates()
    occ["first_ts"] = occ["window"] + pd.Timedelta(minutes=1)
    res = find_precursors(occ, grid, starts, in_inc, horizon=3, minutes=5)
    top = res[0]
    assert top["event_id"] == 7 and top["significant"] and top["lift"] > 3
    assert 5 <= top["median_lead_minutes"] <= 15
    assert not any(r["significant"] for r in res if r["event_id"] != 7)


def test_risk_score_and_precursors_files(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "none")
    run = tmp_path / "hdfs"
    run_pipeline(dataset_id="custom_x", raw_path="data/raw/loghub_2k/HDFS_2k.log", processed_dir=run)
    cfg = load_config(processed_dir=run)
    pred = json.loads(cfg["paths"]["prediction"].read_text())
    prec = json.loads(cfg["paths"]["precursors"].read_text())
    assert pred["model_kind"] == "risk_score"
    assert pred["overall_risk_level"] in ("High", "Medium", "Low")
    assert 0 <= pred["overall_risk_score"] <= 1 and pred["drivers"]
    assert all(r["band_low"] <= r["risk_score"] <= r["band_high"] for r in pred["risk_series"])
    assert {"incidents_used", "enough_history", "precursors", "note"} <= set(prec)
