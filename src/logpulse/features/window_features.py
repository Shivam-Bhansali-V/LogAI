"""Agent 1 (Part 5): Sliding time-window proxy metrics builder (no CPU/RAM needed)."""

from __future__ import annotations

import re
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from logpulse import state as S
from logpulse.config import load_config
from logpulse.logger import get_logger
from logpulse.runmeta import update_run_meta

log = get_logger("features")

RETRY_TIMEOUT_RE = re.compile(
    r"\b(?:retry|retrying|retries|timeout|timed out|sockettimeout|connection reset|refused)\b",
    re.IGNORECASE,
)

# Model input columns (the live pipeline has no label columns at all).
FEATURE_COLS = [
    "n_lines",
    "n_severe",
    "severe_rate",
    "n_warning",
    "warning_rate",
    "n_events",
    "n_new_events",
    "new_template_rate",
    "n_rare_events",
    "n_retries_timeouts",
    "volume_change",
    "event_entropy",
    "top_event_share",
    "n_midplanes",
    "top_midplane_share",
]


NICE_MINUTES = [1, 2, 5, 10, 15, 30, 60, 120, 240, 360, 720, 1440]


def choose_window_minutes(df: pd.DataFrame, configured, target_windows: int = 150) -> int:
    """Adaptive window: the 'nice' size giving about target_windows windows over the file's span.

    A fixed integer in config overrides this.
    """
    if str(configured).isdigit():
        return max(1, int(configured))
    span_min = max(1.0, (df[S.COL_TIMESTAMP].max() - df[S.COL_TIMESTAMP].min()).total_seconds() / 60.0)
    ideal = span_min / max(1, target_windows)
    for m in NICE_MINUTES:
        if m >= ideal:
            return m
    return NICE_MINUTES[-1]


def build_features(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    start = time.time()

    cols = [
        S.COL_TIMESTAMP,
        S.COL_NODE,
        S.COL_MIDPLANE,
        S.COL_COMPONENT,
        S.COL_LEVEL,
        S.COL_EVENT_ID,
        S.COL_CONTENT,
    ]
    df = pq.read_table(cfg["paths"]["parsed"], columns=cols).to_pandas()

    minutes = choose_window_minutes(
        df, cfg["features"].get("window_minutes", "auto"), int(cfg["features"].get("target_windows", 150))
    )
    cfg["features"]["window_minutes"] = minutes
    freq = f"{minutes}min"

    df["window"] = df[S.COL_TIMESTAMP].dt.floor(freq)
    df["is_severe"] = df[S.COL_LEVEL].isin(S.SEVERE_LEVELS)
    df["is_warning"] = df[S.COL_LEVEL] == "WARNING"
    df["is_retry_timeout"] = df[S.COL_CONTENT].astype(str).str.contains(RETRY_TIMEOUT_RE, na=False)

    # Identify rare events (< 0.5% of total lines, at least < 5 occurrences or bottom quartile)
    ev_counts = df[S.COL_EVENT_ID].value_counts()
    rare_thresh = max(3, int(len(df) * 0.005))
    rare_ids = set(ev_counts[ev_counts <= rare_thresh].index.tolist())
    df["is_rare"] = df[S.COL_EVENT_ID].isin(rare_ids)

    feat = df.groupby("window").agg(
        n_lines=(S.COL_EVENT_ID, "size"),
        n_severe=("is_severe", "sum"),
        n_warning=("is_warning", "sum"),
        n_events=(S.COL_EVENT_ID, "nunique"),
        n_nodes=(S.COL_NODE, "nunique"),
        n_midplanes=(S.COL_MIDPLANE, "nunique"),
        n_rare_events=("is_rare", "sum"),
        n_retries_timeouts=("is_retry_timeout", "sum"),
    )

    ev = df.groupby(["window", S.COL_EVENT_ID], observed=True).size().rename("c").reset_index()
    total = ev.groupby("window")["c"].transform("sum")
    p = ev["c"] / total
    ev["plogp"] = p * np.log(p)
    feat["event_entropy"] = -ev.groupby("window")["plogp"].sum()
    top_ev = ev.loc[ev.groupby("window")["c"].idxmax()].set_index("window")
    feat["top_event"] = top_ev[S.COL_EVENT_ID]
    feat["top_event_share"] = top_ev["c"] / feat["n_lines"]

    mp = df.groupby(["window", S.COL_MIDPLANE], observed=True).size().rename("c").reset_index()
    top_mp = mp.loc[mp.groupby("window")["c"].idxmax()].set_index("window")
    feat["top_midplane"] = top_mp[S.COL_MIDPLANE].astype(str)
    feat["top_midplane_share"] = top_mp["c"] / feat["n_lines"]

    first_seen = df.groupby(S.COL_EVENT_ID)["window"].min()
    feat["n_new_events"] = first_seen.value_counts().reindex(feat.index, fill_value=0)

    # Cap quiet gap filling to avoid creating millions of empty rows on sparse multi-year timestamps
    raw_span_windows = int((feat.index.max() - feat.index.min()).total_seconds() / (minutes * 60)) + 1
    if raw_span_windows <= 50000:
        full_range = pd.date_range(feat.index.min(), feat.index.max(), freq=freq)
        feat = feat.reindex(full_range)
    feat.index.name = "window"

    count_cols = [
        "n_lines",
        "n_severe",
        "n_warning",
        "n_events",
        "n_nodes",
        "n_midplanes",
        "n_new_events",
        "n_rare_events",
        "n_retries_timeouts",
    ]
    feat[count_cols] = feat[count_cols].fillna(0).astype(int)
    for c in ["event_entropy", "top_event_share", "top_midplane_share"]:
        feat[c] = feat[c].fillna(0.0)
    feat["top_event"] = feat["top_event"].fillna(-1).astype(int)
    feat["top_midplane"] = feat["top_midplane"].fillna("none")
    denom = feat["n_lines"].replace(0, np.nan)
    feat["severe_rate"] = (feat["n_severe"] / denom).fillna(0.0)
    feat["warning_rate"] = (feat["n_warning"] / denom).fillna(0.0)
    feat["new_template_rate"] = (feat["n_new_events"] / feat["n_events"].replace(0, np.nan)).fillna(0.0)
    prev_lines = feat["n_lines"].shift(1).replace(0, np.nan)
    feat["volume_change"] = ((feat["n_lines"] - feat["n_lines"].shift(1)) / prev_lines).fillna(0.0).clip(-1.0, 10.0)

    feat.reset_index().to_parquet(cfg["paths"]["features"], index=False)
    update_run_meta(cfg, window_minutes=minutes, n_windows=int(len(feat)))

    summary = {
        "agent": "features",
        "window_minutes": minutes,
        "windows": int(len(feat)),
        "windows_with_logs": int((feat["n_lines"] > 0).sum()),
        "seconds": round(time.time() - start, 1),
    }
    log.info(f"Done: {summary}")
    return summary


if __name__ == "__main__":
    build_features()
