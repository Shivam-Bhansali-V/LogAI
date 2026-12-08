"""BGL supercomputer log adapter (standardized multi-dataset schema)."""

from __future__ import annotations

import pandas as pd

from logpulse.adapters.base import finalize_frame
from logpulse import state as S


def parse_lines(lines):
    """Turn a list of raw BGL lines into a standardized DataFrame. Returns (df, bad_count)."""
    rows = []
    bad = 0

    for line in lines:
        parts = line.rstrip("\n").split(None, 9)
        if len(parts) < 9:
            bad += 1
            continue

        label, unix_ts, _date, node, full_time, _node2, _type, component, level = parts[:9]
        content = parts[9] if len(parts) == 10 else ""
        rows.append((label, unix_ts, full_time, node, component, level, content))

    df = pd.DataFrame(
        rows,
        columns=[S.COL_LABEL, "unix_ts", "full_time", S.COL_NODE, S.COL_COMPONENT, S.COL_LEVEL, S.COL_CONTENT],
    )
    if df.empty:
        return finalize_frame(df), bad

    # Microsecond full time first (Team B), whole-second epoch as fallback.
    ts = pd.to_datetime(df["full_time"], format="%Y-%m-%d-%H.%M.%S.%f", errors="coerce")
    epoch = pd.to_datetime(pd.to_numeric(df["unix_ts"], errors="coerce"), unit="s", errors="coerce")
    df[S.COL_TIMESTAMP] = ts.fillna(epoch)
    df = df.drop(columns="full_time")
    missing_time = df[S.COL_TIMESTAMP].isna()
    bad += int(missing_time.sum())
    df = df[~missing_time].drop(columns="unix_ts")

    df[S.COL_IS_ALERT] = df[S.COL_LABEL] != "-"

    p0 = df[S.COL_NODE].str.split("-").str[0]
    p1 = df[S.COL_NODE].str.split("-").str[1]
    is_rack = p0.str.match(r"^R\d+$").fillna(False).astype(bool)
    is_mid = p1.str.match(r"^M\d+$").fillna(False).astype(bool)
    df[S.COL_RACK] = p0.where(is_rack, "cluster")
    df[S.COL_MIDPLANE] = (p0 + "-" + p1).where(is_rack & is_mid, df[S.COL_COMPONENT])
    df[S.COL_TRACE_ID] = df[S.COL_NODE]

    return finalize_frame(df), bad
