"""Scoring of a window flag vector against labelled incidents (offline only).

Definitions (docs/EVALUATION.md):
  window P/R/F1   flagged windows vs windows that contain an abnormal record
  incident recall an incident is caught if a flagged window overlaps [start - horizon, end]
  alarms          flagged windows closer than `gap` merge into one alarm; alarm time =
                  END of its first (trigger) window
  early warning   an eligible alarm (no incident in progress, none started within
                  clean_before before it) followed by an incident start within horizon
Warm-up: the first `warmup` fraction of windows is excluded (flags and incident starts).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

LEAD_BUCKETS = [(0, 15), (15, 30), (30, 60), (60, 120)]


def window_truth(grid: pd.DatetimeIndex, truth: pd.DataFrame, minutes: int) -> np.ndarray:
    w = truth.loc[truth["abnormal"], "timestamp"].dt.floor(f"{minutes}min")
    return np.asarray(grid.isin(w.unique()))


def make_alarms(grid: pd.DatetimeIndex, flags: np.ndarray, minutes: int, gap: pd.Timedelta) -> list[dict]:
    step = pd.Timedelta(minutes=minutes)
    alarms: list[dict] = []
    for ws in grid[flags]:
        if alarms and ws - alarms[-1]["last"] <= gap:
            alarms[-1]["last"] = ws
        else:
            alarms.append({"first": ws, "last": ws, "time": ws + step})
    for a in alarms:
        a["end"] = a["last"] + step
    return alarms


def score(grid: pd.DatetimeIndex, flags: np.ndarray, wtruth: np.ndarray, incidents: list[dict], minutes: int,
          horizon: pd.Timedelta, gap: pd.Timedelta, clean_before: pd.Timedelta, warmup: float = 0.1) -> dict:
    flags = np.asarray(flags, dtype=bool).copy()
    n = len(grid)
    w0 = int(n * warmup)
    flags[:w0] = False
    warm_end = grid[w0] if n else None
    step = pd.Timedelta(minutes=minutes)
    incs = [i for i in incidents if warm_end is None or i["start"] >= warm_end]

    live = np.arange(n) >= w0
    tp = int((flags & wtruth & live).sum())
    fp = int((flags & ~wtruth & live).sum())
    fn = int((~flags & wtruth & live).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0

    fl_start = grid[flags]
    fl_end = fl_start + step
    caught = sum(bool(((fl_end > i["start"] - horizon) & (fl_start <= i["end"])).any()) for i in incs)

    alarms = make_alarms(grid, flags, minutes, gap)
    hits, early_incs, leads, eligible = 0, set(), [], 0
    for a in alarms:
        t = a["time"]
        if any(a["end"] > i["start"] - horizon and a["first"] <= i["end"] for i in incidents):
            hits += 1
        in_progress = any(i["start"] <= t <= i["end"] for i in incidents)
        recent = any(t - clean_before <= i["start"] < t for i in incidents)
        if in_progress or recent:
            continue
        eligible += 1
        nxt = [i for i in incs if t < i["start"] <= t + horizon]
        if nxt:
            first = min(nxt, key=lambda i: i["start"])
            early_incs.add(first["start"])
            leads.append((first["start"] - t).total_seconds() / 60)
    days = max(1e-9, (grid[-1] + step - warm_end).total_seconds() / 86400) if n else 1.0
    return {
        "flagged_windows": int(flags.sum()),
        "window_precision": round(prec, 4),
        "window_recall": round(rec, 4),
        "window_f1": round(2 * prec * rec / (prec + rec), 4) if prec + rec else 0.0,
        "incidents": len(incs),
        "incident_recall": round(caught / len(incs), 4) if incs else None,
        "alarms": len(alarms),
        "alarm_precision": round(hits / len(alarms), 4) if alarms else 0.0,
        "false_alarms_per_day": round((len(alarms) - hits) / days, 3),
        "eligible_alarms": eligible,
        "early_warnings": len(leads),
        "early_recall": round(len(early_incs) / len(incs), 4) if incs else None,
        "median_lead_minutes": round(float(np.median(leads)), 1) if leads else None,
        "lead_buckets": {f"{lo}-{hi}": sum(lo <= x < hi for x in leads) for lo, hi in LEAD_BUCKETS},
    }


def chance(grid, flags, wtruth, incidents, minutes, horizon, gap, clean_before, rolls: int = 10, seed: int = 0) -> dict:
    """Circular shifts of the detector's own flags: same alarm count and shape, random timing."""
    n = len(grid)
    if n < 10:
        return {"rolls": 0}
    offs = np.random.default_rng(seed).integers(int(0.1 * n), int(0.9 * n), size=rolls)
    rows = [score(grid, np.roll(flags, int(k)), wtruth, incidents, minutes, horizon, gap, clean_before) for k in offs]

    def mean(key: str) -> float:
        return round(float(np.mean([r[key] or 0.0 for r in rows])), 4)

    return {"rolls": rolls, "offsets": [int(k) for k in offs], "window_precision": mean("window_precision"),
            "incident_recall": mean("incident_recall"), "early_recall": mean("early_recall"),
            "alarm_precision": mean("alarm_precision")}
