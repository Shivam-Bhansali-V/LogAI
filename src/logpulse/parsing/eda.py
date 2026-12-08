"""Agent 1 (Part 4): Exploratory data analysis & schema summary across any dataset."""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import pyarrow.parquet as pq

from logpulse import state as S
from logpulse.config import load_config
from logpulse.logger import get_logger

log = get_logger("eda")


def save_plots(daily: pd.DataFrame, level_counts: dict, top_events: list[dict], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if not daily.empty:
        fig, ax = plt.subplots(figsize=(10, 3.5))
        ax.plot(daily["day"], daily["lines"], label="all lines")
        ax.plot(daily["day"], daily["severe_lines"].clip(lower=1), label="severe lines")
        ax.set_yscale("log")
        ax.set_title("Log volume over time")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / "daily_volume.png", dpi=110)
        plt.close(fig)

    if level_counts:
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.bar(list(level_counts.keys()), list(level_counts.values()))
        ax.set_yscale("log")
        ax.set_title("Lines per severity level")
        fig.tight_layout()
        fig.savefig(out_dir / "level_distribution.png", dpi=110)
        plt.close(fig)

    if top_events:
        top = top_events[:10]
        fig, ax = plt.subplots(figsize=(10, 4.5))
        ax.barh([e["representative"][:60] for e in top], [e["lines"] for e in top])
        ax.invert_yaxis()
        ax.set_title("Top 10 events by line count")
        fig.tight_layout()
        fig.savefig(out_dir / "top_events.png", dpi=110)
        plt.close(fig)


def run_eda(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    start = time.time()

    cols = [
        S.COL_TIMESTAMP,
        S.COL_NODE,
        S.COL_RACK,
        S.COL_MIDPLANE,
        S.COL_COMPONENT,
        S.COL_LEVEL,
        S.COL_EVENT_ID,
    ]
    df = pq.read_table(cfg["paths"]["parsed"], columns=cols).to_pandas(strings_to_categorical=True)

    with open(cfg["paths"]["templates"], "r", encoding="utf-8") as f:
        catalog = json.load(f)
    name_of = {e["event_id"]: e["representative"] for e in catalog["events"]}

    severe = df[S.COL_LEVEL].isin(S.SEVERE_LEVELS)
    first, last = df[S.COL_TIMESTAMP].min(), df[S.COL_TIMESTAMP].max()
    span_hours = round(max(0.01, (last - first).total_seconds() / 3600.0), 2)
    days = max(1, int((last - first).days) or 1)

    level_counts = {str(k): int(v) for k, v in df[S.COL_LEVEL].value_counts().items()}
    component_counts = {str(k): int(v) for k, v in df[S.COL_COMPONENT].value_counts().head(12).items()}

    lines_per_event = df[S.COL_EVENT_ID].value_counts()
    severe_per_event = df.loc[severe, S.COL_EVENT_ID].value_counts()

    def event_row(eid):
        eid = int(eid)
        return {
            "event_id": eid,
            "representative": name_of.get(eid, ""),
            "lines": int(lines_per_event.get(eid, 0)),
            "severe_lines": int(severe_per_event.get(eid, 0)),
        }

    top_events = [event_row(e) for e in lines_per_event.head(15).index]
    top_severe_events = [event_row(e) for e in severe_per_event.head(10).index]

    bucket = "D" if span_hours >= 48 else "h"
    tmp = pd.DataFrame({
        "day": df[S.COL_TIMESTAMP].dt.floor(bucket),
        "severe": severe,
    })
    daily = tmp.groupby("day").agg(
        lines=("severe", "size"),
        severe_lines=("severe", "sum"),
    ).reset_index()
    daily["error_rate"] = daily["severe_lines"] / daily["lines"].replace(0, 1)
    daily.to_parquet(cfg["paths"]["daily_metrics"], index=False)

    summary = {
        "dataset_id": cfg.get("active_dataset", "custom"),
        "total_lines": int(len(df)),
        "first_timestamp": str(first),
        "last_timestamp": str(last),
        "days": days,
        "span_hours": span_hours,
        "n_nodes": int(df[S.COL_NODE].nunique()),
        "n_racks": int(df[S.COL_RACK].nunique()),
        "n_services": int(df[S.COL_MIDPLANE].nunique()),
        "n_components": int(df[S.COL_COMPONENT].nunique()),
        "n_templates": int(catalog["total_templates"]),
        "n_events": int(catalog["total_events"]),
        "level_counts": level_counts,
        "component_counts": component_counts,
        "top_events": top_events,
        "top_severe_events": top_severe_events,
        "seconds": round(time.time() - start, 1),
    }
    with open(cfg["paths"]["eda_summary"], "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    save_plots(daily, level_counts, top_events, Path(cfg["paths"]["processed_dir"]) / "eda_plots")
    log.info(f"{summary['total_lines']:,} lines, {span_hours}h span, {summary['n_events']} events")
    return summary


if __name__ == "__main__":
    run_eda()
