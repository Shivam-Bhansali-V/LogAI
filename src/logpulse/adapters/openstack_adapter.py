"""OpenStack Nova log adapter (supports OpenStack_2k.log and multi-file CloudLab folder)."""

from __future__ import annotations

import re
from typing import Iterable, Tuple

import pandas as pd

from logpulse.adapters.base import finalize_frame
from logpulse import state as S

# Matches both:
#   nova-api.log.1.2017-05-16_13:53:08 2017-05-16 00:00:00.008 25746 INFO nova.osapi... [req-...] msg
#   2017-05-16 00:00:00.008 25746 INFO nova.osapi... [req-...] msg
OPENSTACK_RE = re.compile(
    r"^(?:(?P<logfile>\S+)\s+)?(?P<ts>\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}(?:\.\d+)?)\s+(?P<pid>\d+)\s+(?P<level>[A-Z]+)\s+(?P<component>\S+)\s+(?:\[(?P<ctx>[^\]]*)\]\s*)?(?P<content>.*)$"
)
INSTANCE_RE = re.compile(r"\[instance:\s*([0-9a-f-]+)\]", re.IGNORECASE)
REQ_RE = re.compile(r"(req-[0-9a-f-]+)", re.IGNORECASE)


def parse_lines(lines: Iterable[str], dataset_meta: dict | None = None) -> Tuple[pd.DataFrame, int]:
    """Parse OpenStack logs into standardized DataFrame.

    Labels (anomaly_labels.txt) are never read here; scripts/evaluate.py maps them
    onto the extracted VM entities offline.
    """
    rows = []
    bad = 0

    for raw in lines:
        line = raw.rstrip("\r\n")
        if not line:
            continue
        m = OPENSTACK_RE.match(line)
        if not m:
            bad += 1
            continue

        d = m.groupdict()
        content = d["content"] or ""
        ctx = d.get("ctx") or ""
        logfile = d.get("logfile") or ""

        inst_m = INSTANCE_RE.search(content)
        req_m = REQ_RE.search(ctx)
        inst_id = inst_m.group(1).lower() if inst_m else ""
        trace_id = inst_id or (req_m.group(1) if req_m else f"pid-{d['pid']}")

        is_alert = False
        lbl = "-"
        comp = d["component"].strip()
        service_group = ".".join(comp.split(".")[:2]) if "." in comp else comp
        node = logfile.split(".")[0] if logfile else f"nova-pid-{d['pid']}"

        rows.append((lbl, is_alert, d["ts"], node, "openstack-cloud", service_group, comp, d["level"], trace_id, content))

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

    df[S.COL_TIMESTAMP] = pd.to_datetime(df["raw_ts"], errors="coerce")
    invalid = df[S.COL_TIMESTAMP].isna()
    bad += int(invalid.sum())
    df = df[~invalid].drop(columns="raw_ts")
    return finalize_frame(df), bad
