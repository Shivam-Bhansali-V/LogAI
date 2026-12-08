"""Run metadata shared by every stage: time mode, timestamp layout, window size."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

TIME_MODE_TIMESTAMPS = "timestamps"
TIME_MODE_SEQUENCE = "sequence"  # no timestamps found: 1 record = 1 second of "log time"


def load_run_meta(cfg: dict) -> dict:
    path = Path(cfg["paths"]["run_meta"])
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def update_run_meta(cfg: dict, **fields: Any) -> dict:
    meta = load_run_meta(cfg)
    meta.update(fields)
    with open(cfg["paths"]["run_meta"], "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, default=str)
    return meta


def window_minutes(cfg: dict) -> int:
    """Window size chosen for this run (falls back to the configured value, then 5)."""
    meta_val = load_run_meta(cfg).get("window_minutes")
    if meta_val:
        return int(meta_val)
    conf = cfg.get("features", {}).get("window_minutes")
    try:
        return max(1, int(conf))
    except (TypeError, ValueError):
        return 5
