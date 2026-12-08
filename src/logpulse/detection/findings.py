"""Agent 2 (Evidence Assembler): attaches representative log snippets and metrics to verified anomalies."""

from __future__ import annotations

import json
import time
from collections import Counter
from datetime import datetime

import pandas as pd
import pyarrow.parquet as pq

from logpulse import state as S
from logpulse.config import load_config
from logpulse.logger import get_logger
from logpulse.runmeta import window_minutes

log = get_logger("findings")

TOP_N = 25
EVIDENCE_LINES = 6


def get_evidence(parsed_path, peak: pd.Timestamp, minutes: int) -> list[str]:
    cols = [S.COL_TIMESTAMP, S.COL_NODE, S.COL_COMPONENT, S.COL_LEVEL, S.COL_EVENT_ID, S.COL_CONTENT]
    table = pq.read_table(
        parsed_path,
        columns=cols,
        filters=[
            (S.COL_TIMESTAMP, ">=", peak.to_pydatetime()),
            (S.COL_TIMESTAMP, "<", (peak + pd.Timedelta(minutes=minutes)).to_pydatetime()),
        ],
    )
    df = table.to_pandas()
    if df.empty:
        return []
    df["severe"] = df[S.COL_LEVEL].isin(S.SEVERE_LEVELS)
    df = df.sort_values(["severe", S.COL_TIMESTAMP], ascending=[False, True])
    df = df.drop_duplicates(S.COL_EVENT_ID).head(EVIDENCE_LINES)
    return [
        f"{r[S.COL_TIMESTAMP]} | {r[S.COL_COMPONENT]} ({r[S.COL_NODE]}) | {r[S.COL_LEVEL]} | {str(r[S.COL_CONTENT])[:160]}"
        for _, r in df.iterrows()
    ]


def run_findings(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    started = time.time()

    with open(cfg["paths"]["verified"], "r", encoding="utf-8") as f:
        verified = json.load(f)
    feat = pd.read_parquet(cfg["paths"]["features"]).set_index("window")
    minutes = window_minutes(cfg)

    with open(cfg["paths"]["templates"], "r", encoding="utf-8") as f:
        catalog = json.load(f)
    name_of = {e["event_id"]: e["representative"] for e in catalog["events"]}
    with open(cfg["paths"]["eda_summary"], "r", encoding="utf-8") as f:
        eda = json.load(f)

    # Prefer confirmed, include downgraded if confirmed is empty so short datasets still get evidence
    active = [x for x in verified["findings"] if x["verdict"] == S.CONFIRMED]
    if not active:
        active = [x for x in verified["findings"] if x["verdict"] == S.DOWNGRADED]

    top = []
    for x in active[:TOP_N]:
        peak = pd.Timestamp(x["peak_window"])
        row = feat.loc[peak]
        x["evidence"] = x.get("evidence") or get_evidence(cfg["paths"]["parsed"], peak, minutes)
        x["peak_metrics"] = {
            "n_lines": int(row["n_lines"]),
            "n_severe": int(row["n_severe"]),
            "severe_rate": round(float(row["severe_rate"]), 3),
            "n_new_events": int(row["n_new_events"]),
            "n_retries_timeouts": int(row.get("n_retries_timeouts", 0)),
            "n_midplanes": int(row["n_midplanes"]),
            "top_event": name_of.get(int(row["top_event"]), "none"),
        }
        top.append(x)

    scopes = Counter(x["scope"] for x in active)
    affected = [{"scope": s, "anomalies": n} for s, n in scopes.most_common(10)]
    signals = Counter(r.split(" ")[0] for x in active for r in x["reasons"] if " = " in r)
    events = Counter(
        name_of.get(int(feat.loc[pd.Timestamp(x["peak_window"]), "top_event"]), "none") for x in active
    )

    findings = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "dataset": {
            k: eda[k]
            for k in ("dataset_id", "total_lines", "first_timestamp", "last_timestamp", "days", "span_hours", "n_nodes", "n_events")
            if k in eda
        },
        "pipeline": verified["summary"],
        "top_findings": top,
        "affected_scopes": affected,
        "early_signals": dict(signals.most_common()),
        "triggering_events": [{"event": e, "anomalies": n} for e, n in events.most_common(8)],
        "day2_handoff": {
            "files": [cfg["paths"][k].name for k in ("parsed", "features", "templates", "verified")],
            "confirmed_windows": [
                {
                    "start": x["window_start"],
                    "end": x["window_end"],
                    "scope": x["scope"],
                    "peak_window": x["peak_window"],
                    "verdict": x["verdict"],
                    "score": x["score"],
                }
                for x in active
            ],
        },
    }
    with open(cfg["paths"]["findings"], "w", encoding="utf-8") as f:
        json.dump(findings, f, indent=2)

    result = {"agent": "findings", "confirmed": len(active), "with_evidence": len(top), "seconds": round(time.time() - started, 1)}
    log.info(f"Done: {result}")
    return result


if __name__ == "__main__":
    run_findings()
