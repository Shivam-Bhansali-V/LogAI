"""evaluate_run(): score a finished run folder against labels and write evaluation.json."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from logpulse import state as S
from logpulse.evaluation.bgl_proof import bgl_proof
from logpulse.evaluation.labels import detect_dataset, group_incidents, truth_frame
from logpulse.evaluation.metrics import chance, score, window_truth

MIN_STRENGTH = 0.15


def _flags_from_findings(grid, findings, verdicts, minutes) -> np.ndarray:
    flags = np.zeros(len(grid), dtype=bool)
    step = pd.Timedelta(minutes=minutes)
    for f in findings:
        if verdicts is None or f.get("verdict") in verdicts:
            s, e = pd.Timestamp(f["window_start"]), pd.Timestamp(f["window_end"])
            flags |= np.asarray((grid >= s) & (grid + step <= e + pd.Timedelta(seconds=1)))
    return flags


def _precursor_check(run, grid, minutes, incidents, horizon) -> list[dict]:
    path = run / "precursors.json"
    if not path.exists():
        return []
    precs = json.loads(path.read_text(encoding="utf-8")).get("precursors", [])
    if not precs or not incidents:
        return []
    df = pq.read_table(run / "parsed.parquet", columns=[S.COL_TIMESTAMP, S.COL_EVENT_ID]).to_pandas()
    starts = np.array(sorted(i["start"] for i in incidents), dtype="datetime64[ns]")
    h = np.timedelta64(int(horizon.total_seconds()), "s")

    def followed(times: np.ndarray) -> float:
        pos = np.searchsorted(starts, times, side="right")
        ok = pos < len(starts)
        nxt = np.where(ok, starts[np.minimum(pos, len(starts) - 1)], times)
        return float((ok & (nxt - times <= h)).mean()) if len(times) else 0.0

    ends = (grid + pd.Timedelta(minutes=minutes)).to_numpy(dtype="datetime64[ns]")
    base = followed(ends)
    out = []
    for p in precs:
        ev = int(p["event_id"])
        t = df.loc[df[S.COL_EVENT_ID] == ev, S.COL_TIMESTAMP].dt.floor(f"{minutes}min").unique()
        t = (pd.DatetimeIndex(t) + pd.Timedelta(minutes=minutes)).to_numpy(dtype="datetime64[ns]")
        rate = followed(t)
        out.append({"event_id": ev, "occurrence_windows": int(len(t)), "followed_by_incident": round(rate, 4),
                    "chance_rate": round(base, 4), "lift_vs_chance": round(rate / base, 3) if base else None,
                    "pipeline_significant": bool(p.get("significant"))})
    return out


def evaluate_run(run: str | Path, dataset: str = "auto", raw: str | None = None, horizon: str = "60min",
                 gap: str = "30min", clean_before: str = "60min", root: Path = Path(".")) -> dict:
    run = Path(run)
    dataset = detect_dataset(run) if dataset == "auto" else dataset
    H, G, C = pd.Timedelta(horizon), pd.Timedelta(gap), pd.Timedelta(clean_before)
    meta = json.loads((run / "run_meta.json").read_text(encoding="utf-8"))
    minutes = int(meta.get("window_minutes", 5))
    feat = pd.read_parquet(run / "features.parquet")
    grid = pd.DatetimeIndex(feat["window"])

    truth = truth_frame(run, dataset, raw, root)
    incidents = group_incidents(truth, G)
    wtruth = window_truth(grid, truth, minutes)
    notes = []
    if meta.get("time_mode") == "sequence":
        notes.append("sequence mode: times are record positions, lead times are not clock minutes")

    def sc(flags):
        return score(grid, flags, wtruth, incidents, minutes, H, G, C)

    rows = []
    findings = json.loads((run / "verified.json").read_text(encoding="utf-8")).get("findings", []) if (run / "verified.json").exists() else []
    main_flags = None
    for name, verdicts in (("confirmed", {"confirmed"}), ("confirmed+downgraded", {"confirmed", "downgraded"}), ("all_candidates", None)):
        flags = _flags_from_findings(grid, findings, verdicts, minutes)
        if name == "confirmed+downgraded":
            main_flags = flags
        rows.append({"name": name, **sc(flags)})
    if (run / "signals.parquet").exists():
        sig = pd.read_parquet(run / "signals.parquet", columns=["window_start", "signal", "strength"])
        for name, g in sig[sig["strength"] >= MIN_STRENGTH].groupby("signal"):
            rows.append({"name": f"signal:{name}", **sc(np.asarray(grid.isin(g["window_start"])))})
    else:
        notes.append("signals.parquet not available in this run")

    lv = pq.read_table(run / "parsed.parquet", columns=[S.COL_TIMESTAMP, S.COL_LEVEL]).to_pandas()
    err_w = lv.loc[lv[S.COL_LEVEL].isin(S.SEVERE_LEVELS), S.COL_TIMESTAMP].dt.floor(f"{minutes}min").unique()
    del lv
    any_err = sc(np.asarray(grid.isin(err_w)))
    ch = chance(grid, main_flags, wtruth, incidents, minutes, H, G, C)
    det = rows[1]
    if ch.get("rolls"):
        ch["lift_over_chance"] = {k: (round(det[k] / ch[k], 3) if ch[k] else None)
                                  for k in ("window_precision", "incident_recall", "early_recall") if det[k] is not None}

    result = {
        "dataset": dataset,
        "run": str(run),
        "evaluated_at": datetime.now().isoformat(timespec="seconds"),
        "window_minutes": minutes,
        "incidents": [{"start": str(i["start"]), "end": str(i["end"]), "lines": i["lines"]} for i in incidents],
        "settings": {"horizon": horizon, "gap": gap, "clean_before": clean_before, "warmup": 0.1,
                     "signal_min_strength": MIN_STRENGTH, "abnormal_records": int(truth["abnormal"].sum())},
        "rows": rows,
        "baselines": {"any_error": any_err},
        "chance": ch,
        "precursor_check": _precursor_check(run, grid, minutes, incidents, H),
        "bgl_proof": bgl_proof(feat, incidents, minutes) if dataset == "bgl" else {"available": False, "reason": "BGL only"},
        "notes": notes,
    }
    (run / "evaluation.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    return result


def table(result: dict) -> str:
    keys = ["window_precision", "window_recall", "incident_recall", "alarm_precision", "false_alarms_per_day",
            "early_recall", "median_lead_minutes"]
    lines = [f"{result['dataset']}  incidents={len(result['incidents'])}  window={result['window_minutes']} min",
             f"{'detector':24s}" + "".join(f"{k[:12]:>13s}" for k in keys)]
    rows = result["rows"] + [{"name": "baseline:any_error", **result["baselines"]["any_error"]}]
    if result["chance"].get("rolls"):
        rows.append({"name": "chance (mean)", **result["chance"]})
    for r in rows:
        lines.append(f"{r['name'][:24]:24s}" + "".join(f"{('-' if r.get(k) is None else r.get(k)):>13}" for k in keys))
    return "\n".join(lines)
