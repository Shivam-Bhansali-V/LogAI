"""Agent 2 (Verifier): Skeptic — filters false alarms using persistence, agreement, rhythm, and noise checks."""

from __future__ import annotations

import json
import time
from collections import Counter

import pandas as pd

from logpulse.config import load_config
from logpulse.logger import get_logger
from logpulse.runmeta import window_minutes
from logpulse.state import CONFIRMED, DOWNGRADED, REJECTED, Finding

log = get_logger("skeptic")

DAILY_RHYTHM_PERCENTILE = 0.85
ROUTINE_EVENT_SEVERE_SHARE = 0.10
ROUTINE_WINDOW_SEVERE_RATE = 0.05


def tag(ok: bool) -> str:
    return "PASS" if ok else "FAIL"


def run_skeptic(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    scfg = cfg["skeptic"]
    started = time.time()

    with open(cfg["paths"]["candidates"], "r", encoding="utf-8") as f:
        candidates = [Finding(**c) for c in json.load(f)]
    feat = pd.read_parquet(cfg["paths"]["features"]).set_index("window")
    minutes = window_minutes(cfg)

    feat["hour"] = feat.index.hour
    with open(cfg["paths"]["templates"], "r", encoding="utf-8") as f:
        catalog = json.load(f)
    severe_share = {e["event_id"]: e["severe_share"] for e in catalog["events"]}

    # Adapt persistence requirement for short (<40 window) datasets
    req_persist = int(scfg["persistence_windows"]) if len(feat) >= 40 else 1

    for c in candidates:
        start, end = pd.Timestamp(c.window_start), pd.Timestamp(c.window_end)
        peak = pd.Timestamp(c.peak_window)
        episode = feat.loc[start : end - pd.Timedelta(minutes=minutes)]
        if episode.empty:
            episode = feat.loc[[peak]]
        row = feat.loc[peak]
        notes = []

        n_win = len(episode)
        persistent = n_win >= req_persist
        notes.append(f"{tag(persistent)} persistence: lasted {n_win} window(s) ({n_win * minutes} min), needs {req_persist}")

        agree = len(set(c.detectors)) == 2
        notes.append(f"{tag(agree)} agreement: flagged by {' + '.join(c.detectors)}")

        same_hour = feat[feat["hour"] == peak.hour]
        if len(same_hour) < 4:
            same_hour = feat
        pct = max((same_hour[col] < row[col]).mean() for col in ("n_lines", "n_severe"))
        beyond_rhythm = pct >= DAILY_RHYTHM_PERCENTILE
        notes.append(
            f"{tag(beyond_rhythm)} rhythm: exceeds {pct:.0%} of comparable windows, needs {DAILY_RHYTHM_PERCENTILE:.0%}"
        )

        top_share = float(row["top_event_share"])
        top_sev = severe_share.get(int(row["top_event"]), 1.0)
        noisy = (
            top_share >= scfg["noisy_template_share"]
            and top_sev < ROUTINE_EVENT_SEVERE_SHARE
            and row["severe_rate"] < ROUTINE_WINDOW_SEVERE_RATE
        )
        notes.append(
            f"{tag(not noisy)} noise: top event share {top_share:.0%}, severe share {top_sev:.0%}"
        )
        notes.append(f"INFO severe lines in episode: {int(episode['n_severe'].sum())}; scope: {c.scope}")

        passes = int(persistent) + int(agree) + int(beyond_rhythm)
        if noisy:
            c.verdict = REJECTED
        elif passes == 3 or (passes == 2 and row["severe_rate"] >= 0.15):
            c.verdict = CONFIRMED
        elif passes >= 2:
            c.verdict = DOWNGRADED
        else:
            c.verdict = REJECTED
        c.skeptic_notes = notes

    counts = Counter(c.verdict for c in candidates)
    summary = {
        "candidates": len(candidates),
        "confirmed": counts[CONFIRMED],
        "downgraded": counts[DOWNGRADED],
        "rejected": counts[REJECTED],
    }
    with open(cfg["paths"]["verified"], "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "findings": [c.to_dict() for c in candidates]}, f, indent=2)

    result = {"agent": "skeptic", **summary, "seconds": round(time.time() - started, 1)}
    log.info(f"Done: {result}")
    return result


if __name__ == "__main__":
    run_skeptic()
