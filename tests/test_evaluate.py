"""Evaluation metrics on tiny synthetic frames with known answers."""

import numpy as np
import pandas as pd

from logpulse.evaluation.labels import group_incidents
from logpulse.evaluation.metrics import chance, score, window_truth

MIN = 5
H, G, C = pd.Timedelta("60min"), pd.Timedelta("30min"), pd.Timedelta("60min")


def _setup():
    grid = pd.date_range("2024-01-01", periods=100, freq=f"{MIN}min")
    # one incident: abnormal records 10:00-10:12 (windows 120..)
    ts = pd.date_range("2024-01-01 05:00", periods=3, freq="5min")
    truth = pd.DataFrame({"line_id": [1, 2, 3], "timestamp": ts, "abnormal": True})
    incidents = group_incidents(truth, G)
    return grid, truth, incidents


def test_incident_grouping():
    _, truth, incidents = _setup()
    assert len(incidents) == 1 and incidents[0]["lines"] == 3
    two = pd.concat([truth, truth.assign(timestamp=truth["timestamp"] + pd.Timedelta("3h"))])
    assert len(group_incidents(two, G)) == 2


def test_alarm_10_min_before_and_one_false_alarm():
    grid, truth, incidents = _setup()
    flags = np.zeros(len(grid), dtype=bool)
    p = grid.get_loc(pd.Timestamp("2024-01-01 04:45"))  # window ends 04:50, incident starts 05:00
    flags[p] = True
    flags[grid.get_loc(pd.Timestamp("2024-01-01 07:00"))] = True  # false alarm
    r = score(grid, flags, window_truth(grid, truth, MIN), incidents, MIN, H, G, C)
    assert r["alarms"] == 2
    assert r["alarm_precision"] == 0.5
    assert r["incident_recall"] == 1.0
    assert r["early_warnings"] == 1 and r["early_recall"] == 1.0
    assert r["median_lead_minutes"] == 10.0
    assert r["lead_buckets"]["0-15"] == 1
    assert r["window_precision"] == 0.0 and r["window_recall"] == 0.0


def test_alarm_during_incident_is_not_early():
    grid, truth, incidents = _setup()
    flags = np.zeros(len(grid), dtype=bool)
    flags[grid.get_loc(pd.Timestamp("2024-01-01 05:05"))] = True
    r = score(grid, flags, window_truth(grid, truth, MIN), incidents, MIN, H, G, C)
    assert r["incident_recall"] == 1.0 and r["early_warnings"] == 0 and r["eligible_alarms"] == 0
    assert r["window_precision"] == 1.0


def test_warmup_and_chance_baseline():
    grid, truth, incidents = _setup()
    flags = np.zeros(len(grid), dtype=bool)
    flags[:5] = True  # inside the first 10 % warm-up: ignored
    assert score(grid, flags, window_truth(grid, truth, MIN), incidents, MIN, H, G, C)["alarms"] == 0
    flags[grid.get_loc(pd.Timestamp("2024-01-01 04:45"))] = True
    ch = chance(grid, flags, window_truth(grid, truth, MIN), incidents, MIN, H, G, C)
    assert ch["rolls"] == 10 and all(10 <= k < 90 for k in ch["offsets"])
    assert 0 <= ch["incident_recall"] <= 1
