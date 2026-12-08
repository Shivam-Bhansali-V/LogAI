"""Validation metrics for Doctor and Skeptic against ground-truth labels (when available)."""

from __future__ import annotations

import json

import pandas as pd

from logpulse.config import load_config
from logpulse.logger import get_logger
from logpulse.detection.doctor import compute_baseline_windows

log = get_logger("metrics")

INCIDENT_GAP_MINUTES = 60


def group_incidents(has_alert: pd.Series, gap_minutes: int = INCIDENT_GAP_MINUTES):
    times = has_alert[has_alert].index
    if len(times) == 0:
        return []
    gap = pd.Timedelta(minutes=gap_minutes)
    incidents = []
    start = prev = times[0]
    for t in times[1:]:
        if t - prev > gap:
            incidents.append((start, prev))
            start = t
        prev = t
    incidents.append((start, prev))
    return incidents


def flagged_mask(findings: list[dict], index, minutes: int) -> pd.Series:
    mask = pd.Series(False, index=index)
    for f in findings:
        s, e = pd.Timestamp(f["window_start"]), pd.Timestamp(f["window_end"])
        mask.loc[s : e - pd.Timedelta(minutes=minutes)] = True
    return mask


def evaluate(name: str, findings: list[dict], feat: pd.DataFrame, minutes: int, warmup: int, incidents: list) -> dict:
    gt = feat["gt_has_alert"]
    mask = flagged_mask(findings, feat.index, minutes)
    after = feat.index[warmup:] if len(feat) > warmup + 2 else feat.index

    tp = int((mask & gt)[after].sum())
    flagged = int(mask[after].sum())
    gt_total = int(gt[after].sum())

    prec = round(tp / flagged, 3) if flagged else 0.0
    rec = round(tp / gt_total, 3) if gt_total else 0.0
    f1 = round(2 * prec * rec / (prec + rec), 3) if (prec + rec) else 0.0

    real = 0
    for f in findings:
        s, e = pd.Timestamp(f["window_start"]), pd.Timestamp(f["window_end"])
        real += int(gt.loc[s : e - pd.Timedelta(minutes=minutes)].any())

    hit = sum(int(mask.loc[s:e].any()) for s, e in incidents)

    return {
        "name": name,
        "episodes": len(findings),
        "false_episodes": len(findings) - real,
        "episode_precision": round(real / len(findings), 3) if findings else 0.0,
        "window_precision": prec,
        "window_recall": rec,
        "window_f1": f1,
        "incident_recall": round(hit / len(incidents), 3) if incidents else 0.0,
    }


def run_validation(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    with open(cfg["paths"]["verified"], "r", encoding="utf-8") as f:
        findings = json.load(f)["findings"]
    feat = pd.read_parquet(cfg["paths"]["features"]).set_index("window")
    minutes = max(1, int(round((feat.index[1] - feat.index[0]).total_seconds() / 60.0))) if len(feat) >= 2 else cfg["features"]["window_minutes"]
    warmup = compute_baseline_windows(len(feat), minutes)
    if len(feat) <= warmup + 2:
        warmup = 0

    has_gt = bool(feat["gt_has_alert"].any())
    if not has_gt:
        confirmed = sum(1 for f in findings if f["verdict"] == "confirmed")
        result = {
            "labeled": False,
            "real_incidents": 0,
            "alert_windows": 0,
            "rows": [],
            "false_alarm_reduction": 0.0,
            "lines_per_confirmed_anomaly": int(feat["n_lines"].sum() / confirmed) if confirmed else int(feat["n_lines"].sum()),
            "agent": "validation",
        }
        with open(cfg["paths"]["validation"], "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        return result

    incidents = group_incidents(feat["gt_has_alert"].iloc[warmup:])
    sets = [
        ("Doctor (all flagged)", findings),
        ("Skeptic: confirmed + downgraded", [f for f in findings if f["verdict"] in ("confirmed", "downgraded")]),
        ("Skeptic: confirmed only", [f for f in findings if f["verdict"] == "confirmed"]),
    ]
    rows = [evaluate(n, s, feat, minutes, warmup, incidents) for n, s in sets]

    doctor_false, confirmed_false = rows[0]["false_episodes"], rows[2]["false_episodes"]
    confirmed = rows[2]["episodes"]
    result = {
        "labeled": True,
        "real_incidents": len(incidents),
        "alert_windows": int(feat["gt_has_alert"].iloc[warmup:].sum()),
        "rows": rows,
        "false_alarm_reduction": round((doctor_false - confirmed_false) / doctor_false, 3) if doctor_false else 0.0,
        "lines_per_confirmed_anomaly": int(feat["n_lines"].sum() / confirmed) if confirmed else 0,
        "agent": "validation",
    }
    with open(cfg["paths"]["validation"], "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    log.info(f"Validation: {rows}")
    return result


if __name__ == "__main__":
    run_validation()
