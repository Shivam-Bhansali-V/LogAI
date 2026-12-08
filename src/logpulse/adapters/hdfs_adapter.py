"""HDFS log adapter (HDFS_v1, HDFS_2k, and synthetic HDFS failure-ramp logs)."""

from __future__ import annotations

import re
from typing import Iterable, Tuple

import pandas as pd

from logpulse.adapters.base import finalize_frame
from logpulse import state as S

HDFS_LINE_RE = re.compile(
    r"^(?P<date>\d{6})\s+(?P<time>\d{6})\s+(?P<pid>\d+)\s+(?P<level>\w+)\s+(?P<component>[^:]+):\s*(?P<content>.*)$"
)
BLOCK_RE = re.compile(r"(blk_[A-Za-z0-9_-]+)")
IP_RE = re.compile(r"\b(\d{1,3}(?:\.\d{1,3}){3})\b")


def parse_lines(lines: Iterable[str], dataset_meta: dict | None = None) -> Tuple[pd.DataFrame, int]:
    """Parse HDFS log lines into standardized LogPulse DataFrame (labels are mapped offline by evaluate.py)."""
    rows = []
    bad = 0

    for raw in lines:
        line = raw.rstrip("\r\n")
        if not line:
            continue
        m = HDFS_LINE_RE.match(line)
        if not m:
            bad += 1
            continue

        d = m.groupdict()
        ts_str = f"{d['date']} {d['time']}"
        content = d["content"]
        blk_m = BLOCK_RE.search(content)
        trace_id = blk_m.group(1) if blk_m else f"pid-{d['pid']}"
        ip_m = IP_RE.search(content)
        node = ip_m.group(1) if ip_m else f"dn-pid-{d['pid']}"

        lbl, is_alert = "-", False

        comp = d["component"].strip()
        service_group = comp.split("$")[0] if "$" in comp else comp
        rows.append((lbl, is_alert, ts_str, node, "hdfs-cluster", service_group, comp, d["level"], trace_id, content))

    df = pd.DataFrame(
        rows,
        columns=[
            S.COL_LABEL,
            S.COL_IS_ALERT,
            "raw_ts",
            S.COL_NODE,
            S.COL_RACK,
            S.COL_MIDPLANE,
            S.COL_COMPONENT,
            S.COL_LEVEL,
            S.COL_TRACE_ID,
            S.COL_CONTENT,
        ],
    )
    if df.empty:
        return finalize_frame(df), bad

    df[S.COL_TIMESTAMP] = pd.to_datetime(df["raw_ts"], format="%y%m%d %H%M%S", errors="coerce")
    invalid = df[S.COL_TIMESTAMP].isna()
    bad += int(invalid.sum())
    df = df[~invalid].drop(columns="raw_ts")
    return finalize_frame(df), bad
