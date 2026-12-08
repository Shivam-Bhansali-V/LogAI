"""Offline check of a cyclic run against OpenStack's anomaly_labels.txt (labelled VM ids).

Lives in evaluation/ because it reads labels (docs/CONTRACT.md). Called only after
the run has finished; no agent ever sees its output.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict

import pandas as pd

from logpulse import state as S

UUID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


def evaluate(case) -> Dict[str, Any]:
    """OpenStack only: labelled VM ids (anomaly_labels.txt) vs the VMs the verified claims point at. Read after the run."""
    raw = Path(case.raw_path)
    lbl = (raw if raw.is_dir() else raw.parent) / "anomaly_labels.txt"
    if not lbl.exists():
        return {"available": False}
    labelled = set(UUID_RE.findall(lbl.read_text(encoding="utf-8").lower()))
    from logpulse.cyclic.context import RunContext

    ctx = RunContext(case)
    ctx.until = None
    df = ctx.all_parsed
    vm_of = df[S.COL_ENTITY].astype(str)
    flagged, cited = set(), set()
    for c in case.claims.values():
        if c.kind != "anomaly" or c.status != "verified":
            continue
        rows = ctx.lines(c.evidence_line_ids)
        cited_vms = {e[3:] for e in rows[S.COL_ENTITY].astype(str) if e.startswith("vm:")}
        cited |= cited_vms
        # a claim scoped to one VM flags that VM, even when every line about it is INFO
        # (OpenStack's injected failures are all INFO: slow spawns, not errors)
        if str(c.scope).startswith("vm:"):
            flagged.add(str(c.scope)[3:])
            flagged |= cited_vms
        s, e = pd.Timestamp(c.window_start), pd.Timestamp(c.window_end)
        win = df[(df[S.COL_TIMESTAMP] >= s) & (df[S.COL_TIMESTAMP] < e) & (df["severe"] | df["failure"] | df["warning"] | df["rare"])]
        flagged |= {x[3:] for x in win[S.COL_ENTITY].astype(str) if x.startswith("vm:")}
    all_vms = {x[3:] for x in vm_of if x.startswith("vm:")}
    tp = flagged & labelled
    return {"available": True, "labelled_vms": sorted(labelled), "vms_in_log": len(all_vms),
            "flagged_vms": len(flagged), "labelled_vms_flagged": sorted(tp),
            "recall": round(len(tp) / max(1, len(labelled)), 3), "precision": round(len(tp) / max(1, len(flagged)), 3),
            "labelled_vms_in_cited_evidence": sorted(cited & labelled),
            "note": "labels are read only here, after the run; no agent sees them"}
