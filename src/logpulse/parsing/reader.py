"""Agent 1 (Part 1): Universal Reader — parses raw logs via dataset adapters into parsed.parquet.

Label-free by construction: any ground truth an adapter finds (BGL/Thunderbird
inline labels) is written to labels.parquet, which only scripts/evaluate.py
reads. parsed.parquet carries no label columns.
"""

from __future__ import annotations

import json
import os
import time
from itertools import islice
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

from logpulse.adapters.base import auto_detect_adapter, parse_with_adapter
from logpulse.adapters.sniffer import sniff_layout
from logpulse import state as S
from logpulse.config import load_config
from logpulse.logger import get_logger
from logpulse.parsing.masking import clean_messages, extract_entities, extract_params
from logpulse.runmeta import TIME_MODE_SEQUENCE, TIME_MODE_TIMESTAMPS, update_run_meta

log = get_logger("reader")

SNIFF_LINES = 400
SEQUENCE_ORIGIN = pd.Timestamp("1970-01-01")
LOG_SUFFIXES = (".log", ".txt", ".jsonl", ".json", ".out", "")


def _iter_input_files(raw_path: Path) -> list[Path]:
    if raw_path.is_file():
        return [raw_path]
    if raw_path.is_dir():
        files = sorted(p for p in raw_path.iterdir() if p.is_file() and p.suffix.lower() in LOG_SUFFIXES)
        # Exclude label metadata files
        return [p for p in files if "label" not in p.name.lower() and "readme" not in p.name.lower()]
    return []


def _sample(fpath: Path, n: int = SNIFF_LINES) -> list[str]:
    with open(fpath, "r", encoding="utf-8", errors="replace") as f:
        return [ln for ln in islice(f, n) if ln.strip()]


def read_chunks(fpath: Path, chunk_size: int, budget: int | None):
    """Yield raw lines of one file in chunks, stopping after `budget` lines."""
    total = 0
    with open(fpath, "r", encoding="utf-8", errors="replace") as f:
        while True:
            want = chunk_size if budget is None else min(chunk_size, budget - total)
            if want <= 0:
                return
            lines = list(islice(f, want))
            if not lines:
                return
            total += len(lines)
            yield lines


def _message_for_mining(content: pd.Series) -> pd.Series:
    """First line plus last line of multi-line records (exception type usually sits at the end)."""
    first = content.str.split("\n", n=1).str[0]
    multi = content.str.contains("\n", regex=False)
    last = content.str.rsplit("\n", n=1).str[-1]
    return first.where(~multi, first + " " + last)


def run_reader(cfg: dict | None = None, adapter_override: str | None = None) -> dict:
    """Run the Reader end-to-end across any supported dataset or uploaded log file."""
    cfg = cfg or load_config()
    raw_path = Path(cfg["paths"]["raw_log"])
    out_path = Path(cfg["paths"]["parsed"])

    if not raw_path.exists():
        raise FileNotFoundError(f"Dataset path not found: {raw_path}")

    files = _iter_input_files(raw_path)
    if not files:
        raise FileNotFoundError(f"No log files found in: {raw_path}")

    ds_meta = dict(cfg.get("dataset_meta") or {})
    adapter_name = adapter_override or ds_meta.get("adapter") or "auto"
    if adapter_name == "auto":
        adapter_name = auto_detect_adapter(raw_path)

    start = time.time()
    frames: list[pd.DataFrame] = []
    lines_read = lines_bad = 0
    max_lines = cfg["reader"].get("max_lines")
    chunk_size = int(cfg["reader"].get("chunk_size", 200000))
    layouts: dict[str, dict] = {}
    seq_offset = 0

    log.info(f"Reading {raw_path.name} with adapter='{adapter_name}' (max_lines={max_lines})")

    for fpath in files:
        meta = dict(ds_meta)
        sample = _sample(fpath)
        layout, hit_rate = sniff_layout(sample)
        is_json = bool(sample) and sum(ln.lstrip().startswith("{") for ln in sample) > 0.5 * len(sample)
        meta["_ts_layout"] = layout.name if layout else None
        meta["_json_lines"] = is_json
        layouts[fpath.name] = {
            "layout": "json" if is_json else (layout.name if layout else None),
            "hit_rate": hit_rate,
            "year_assumed": bool(layout and not layout.has_year),
        }
        budget = None if max_lines is None else max(0, int(max_lines) - lines_read)
        file_frames = []
        for lines in tqdm(read_chunks(fpath, chunk_size, budget), unit="chunk", desc=fpath.name):
            lines_read += len(lines)
            df, bad = parse_with_adapter(lines, adapter_name, dataset_meta=meta)
            lines_bad += bad
            if not df.empty:
                file_frames.append(df)
        if not file_frames:
            continue
        fdf = pd.concat(file_frames, ignore_index=True)
        if fdf[S.COL_TIMESTAMP].isna().all():
            # Sequence mode: no timestamps in this file. Order by position, 1 record = 1 s.
            fdf[S.COL_TIMESTAMP] = SEQUENCE_ORIGIN + pd.to_timedelta(seq_offset + fdf.index.to_numpy(), unit="s")
            seq_offset += len(fdf)
            layouts[fpath.name]["layout"] = TIME_MODE_SEQUENCE
        else:
            # Orphan lines before the first timestamp take the next real one (never an invented date).
            fdf[S.COL_TIMESTAMP] = fdf[S.COL_TIMESTAMP].ffill().bfill()
        fdf["source_file"] = fpath.name
        frames.append(fdf)
        if max_lines is not None and lines_read >= int(max_lines):
            break

    if not frames:
        raise ValueError(f"No valid log lines could be parsed from {raw_path} with adapter={adapter_name}")

    full_df = pd.concat(frames, ignore_index=True)
    full_df = full_df.sort_values(S.COL_TIMESTAMP, kind="stable").reset_index(drop=True)
    full_df.insert(0, S.COL_LINE_ID, range(1, len(full_df) + 1))

    content = full_df[S.COL_CONTENT].astype(str)
    mining_text = _message_for_mining(content)
    full_df[S.COL_CLEAN] = clean_messages(mining_text)
    full_df[S.COL_PARAMS] = extract_params(mining_text)
    full_df[S.COL_ENTITY] = extract_entities(content)

    # Ground truth goes to its own file; the live pipeline never sees it.
    labels = full_df[[S.COL_LINE_ID, S.COL_TIMESTAMP, S.COL_LABEL, S.COL_IS_ALERT, S.COL_ENTITY, S.COL_TRACE_ID]]
    labels.to_parquet(cfg["paths"]["labels"], index=False)
    full_df = full_df.drop(columns=[S.COL_LABEL, S.COL_IS_ALERT])

    tmp_path = out_path.with_suffix(".tmp")
    pq.write_table(pa.Table.from_pandas(full_df, preserve_index=False), tmp_path)
    os.replace(tmp_path, out_path)

    seq = all(v["layout"] == TIME_MODE_SEQUENCE for v in layouts.values())
    time_mode = TIME_MODE_SEQUENCE if seq else TIME_MODE_TIMESTAMPS
    update_run_meta(
        cfg,
        source=str(raw_path),
        adapter=adapter_name,
        files=layouts,
        time_mode=time_mode,
        year_assumed=any(v.get("year_assumed") for v in layouts.values()),
    )

    summary = {
        "agent": "reader",
        "adapter": adapter_name,
        "time_mode": time_mode,
        "ts_layouts": json.dumps({k: v["layout"] for k, v in layouts.items()})[:300],
        "lines_read": int(lines_read),
        "rows_parsed": int(len(full_df)),
        "lines_bad": int(lines_bad),
        "multiline_records": int(content.str.contains("\n", regex=False).sum()),
        "first_timestamp": str(full_df[S.COL_TIMESTAMP].min()),
        "last_timestamp": str(full_df[S.COL_TIMESTAMP].max()),
        "seconds": round(time.time() - start, 1),
    }
    log.info(f"Done: {summary}")
    return summary


if __name__ == "__main__":
    run_reader()
