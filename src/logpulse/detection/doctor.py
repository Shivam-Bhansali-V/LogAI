"""Agent 2 (Doctor, part 2): fuse label-free signals into anomaly candidates.

build_signals() writes signals.parquet (one row per window/signal/key). The Doctor
fuses the signals of each window into one score (noisy-OR of the strongest row of
each signal), joins adjacent flagged windows into episodes and writes one Finding
per episode to candidates.json. No labels, no trained model.
"""

from __future__ import annotations

import json
import time
from collections import defaultdict

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from logpulse import state as S
from logpulse.config import load_config
from logpulse.detection.signals import EXTREME, build_signals
from logpulse.logger import get_logger
from logpulse.runmeta import window_minutes
from logpulse.state import Finding

log = get_logger("doctor")

MIN_STRENGTH = 0.15  # weaker rows stay in signals.parquet but do not open an episode
MAX_GAP_WINDOWS = 1  # one quiet window between two flagged ones keeps the episode open
EVIDENCE_PER_FINDING = 8

TYPE_OF_SIGNAL = {
    "error_rate": "error_spike",
    "rare_template": "rare_template_burst",
    "param_outlier": "param_outlier",
    "template_mix": "template_mix",
    "volume": "volume_shift",
}


def fuse_windows(sig: pd.DataFrame) -> pd.DataFrame:
    """Per window: fused score (noisy-OR over signals), max strength, distinct signals."""
    best = sig.groupby(["window_start", "signal"])["strength"].max().reset_index()
    fused = best.groupby("window_start")["strength"].agg(
        fused=lambda s: 1.0 - float(np.prod(1.0 - s.to_numpy())),
        max_strength="max",
        n_signals="size",
    )
    return fused.sort_index()


def _episodes(flagged: list[pd.Timestamp], minutes: int) -> list[list[pd.Timestamp]]:
    out: list[list[pd.Timestamp]] = []
    step = pd.Timedelta(minutes=minutes)
    for ws in sorted(flagged):
        if out and ws - out[-1][-1] <= step * (MAX_GAP_WINDOWS + 1):
            out[-1].append(ws)
        else:
            out.append([ws])
    return out


def format_evidence(parsed_path, line_ids: list[int]) -> dict[int, str]:
    """'L123 | timestamp | component | level | content' for each line id."""
    if not line_ids:
        return {}
    cols = [S.COL_LINE_ID, S.COL_TIMESTAMP, S.COL_COMPONENT, S.COL_LEVEL, S.COL_CONTENT]
    ids = sorted({int(i) for i in line_ids})
    df = pq.read_table(parsed_path, columns=cols, filters=[(S.COL_LINE_ID, "in", ids)]).to_pandas()
    return {
        int(r[S.COL_LINE_ID]): f"L{int(r[S.COL_LINE_ID])} | {r[S.COL_TIMESTAMP]} | {r[S.COL_COMPONENT]} | "
        f"{r[S.COL_LEVEL]} | {str(r[S.COL_CONTENT])[:200]}"
        for _, r in df.iterrows()
    }


def _finding(rows: pd.DataFrame, fused: pd.DataFrame, windows: list[pd.Timestamp], minutes: int) -> Finding:
    peak = fused.loc[windows, "fused"].idxmax()
    ranked = rows.sort_values("strength", ascending=False)
    top = ranked.drop_duplicates("signal")  # strongest row of each signal in the episode
    signals, reasons = [], []
    for _, r in top.iterrows():
        why = json.loads(r["detail"]).get("why", "")
        signals.append({"signal": r["signal"], "strength": round(float(r["strength"]), 3), "why": why})
        reasons.append(f"{r['signal']}: {why}")

    line_ids: list[int] = []
    for detail in ranked["detail"]:
        for lid in json.loads(detail).get("line_ids", []):
            if int(lid) not in line_ids:
                line_ids.append(int(lid))
        if len(line_ids) >= EVIDENCE_PER_FINDING:
            break

    scope_w: dict[str, float] = defaultdict(float)
    for scope, strength in zip(rows["scope"], rows["strength"]):
        if scope and scope != "system":
            scope_w[scope] += float(strength)

    return Finding(
        window_start=str(windows[0]),
        window_end=str(windows[-1] + pd.Timedelta(minutes=minutes)),
        scope=max(scope_w, key=scope_w.get) if scope_w else "system",
        score=round(float(fused.loc[windows, "fused"].max()), 4),
        detectors=sorted(top["signal"].unique().tolist()),
        reasons=reasons,
        peak_window=str(peak),
        type=TYPE_OF_SIGNAL.get(str(top.iloc[0]["signal"]), "error_spike"),
        signals=signals,
        evidence_line_ids=line_ids[:EVIDENCE_PER_FINDING],
    )


def run_doctor(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    start = time.time()
    sig_summary = build_signals(cfg)
    minutes = window_minutes(cfg)

    sig = pd.read_parquet(cfg["paths"]["signals"])
    findings: list[Finding] = []
    if not sig.empty:
        fused = fuse_windows(sig)
        flagged = fused.index[fused["max_strength"] >= MIN_STRENGTH].tolist()
        for windows in _episodes(flagged, minutes):
            rows = sig[sig["window_start"].isin(windows) & (sig["strength"] >= MIN_STRENGTH * 0.5)]
            findings.append(_finding(rows, fused, windows, minutes))

    evidence = format_evidence(cfg["paths"]["parsed"], [i for f in findings for i in f.evidence_line_ids])
    for f in findings:
        f.evidence = [evidence[i] for i in f.evidence_line_ids if i in evidence]

    findings.sort(key=lambda f: -f.score)
    with open(cfg["paths"]["candidates"], "w", encoding="utf-8") as fh:
        json.dump([x.to_dict() for x in findings], fh, indent=2)

    summary = {
        "agent": "doctor",
        "windows": sig_summary.get("windows", 0),
        "signals": sig_summary.get("by_signal", {}),
        "extreme_signals": sig_summary.get("extreme", 0),
        "candidates": len(findings),
        "with_extreme": sum(1 for f in findings if any(s["strength"] >= EXTREME for s in f.signals)),
        "seconds": round(time.time() - start, 1),
    }
    log.info(f"Done: {summary}")
    return summary


if __name__ == "__main__":
    run_doctor()
