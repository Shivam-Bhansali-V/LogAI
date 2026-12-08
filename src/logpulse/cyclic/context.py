"""In-memory view of the ingested run, cut at the case file's visible horizon.

Ingest runs once and writes parquet/json artifacts. Agents read them through
this cache so a step costs milliseconds. Every accessor honours `visible_until`
so the replay back edge (Reality -> Forecaster) really hides the future.
"""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Dict, List

import pandas as pd

from logpulse import state as S
from logpulse.config import load_config
from logpulse.detection.signals import FAILURE_RE, RARE_BELOW, routine_failure_events


@lru_cache(maxsize=4)
def _load(processed_dir: str, dataset_id: str, raw_path: str) -> dict:
    cfg = load_config(dataset_id=dataset_id, raw_path=raw_path or None, processed_dir=processed_dir)
    parsed = pd.read_parquet(cfg["paths"]["parsed"])
    parsed["severe"] = parsed[S.COL_LEVEL].isin(S.SEVERE_LEVELS)
    text = parsed[S.COL_CONTENT].astype(str).str.slice(0, 400)
    parsed["failure"] = (parsed[S.COL_LEVEL] != "DEBUG") & text.str.contains(FAILURE_RE, na=False)
    # a WARNING from a template that fires in most windows (e.g. a periodic cache sweep) is routine, not trouble
    win = parsed[S.COL_TIMESTAMP].dt.floor("1min")
    # same for failure-sounding text logged all day at INFO ("HTTP exception thrown: No instances found")
    parsed["failure"] &= ~parsed[S.COL_EVENT_ID].isin(routine_failure_events(parsed, win))
    coverage = parsed.assign(_w=win).groupby(S.COL_EVENT_ID)["_w"].nunique() / max(1, win.nunique())
    routine = set(coverage[coverage >= 0.2].index)
    parsed["warning"] = parsed[S.COL_LEVEL].isin(["WARNING", "WARN"]) & ~parsed[S.COL_EVENT_ID].isin(routine)
    parsed["rare"] = parsed.groupby(S.COL_EVENT_ID).cumcount() < RARE_BELOW
    features = pd.read_parquet(cfg["paths"]["features"]).set_index("window").sort_index()
    signals = pd.read_parquet(cfg["paths"]["signals"]) if Path(cfg["paths"]["signals"]).exists() else pd.DataFrame()
    with open(cfg["paths"]["templates"], "r", encoding="utf-8") as f:
        catalog = json.load(f)
    return {"cfg": cfg, "parsed": parsed, "features": features, "signals": signals, "catalog": catalog}


class RunContext:
    def __init__(self, case) -> None:
        d = _load(case.processed_dir, case.dataset_id, case.raw_path)
        self.cfg = d["cfg"]
        self.catalog = d["catalog"]
        self.until = pd.Timestamp(case.visible_until) if case.visible_until else None
        self.minutes = max(1, int(case.window_minutes))
        self._parsed, self._features, self._signals = d["parsed"], d["features"], d["signals"]

    # ------------------------------------------------------------ visible slices
    @property
    def parsed(self) -> pd.DataFrame:
        df = self._parsed
        return df if self.until is None else df[df[S.COL_TIMESTAMP] <= self.until]

    @property
    def features(self) -> pd.DataFrame:
        f = self._features
        return f if self.until is None else f[f.index <= self.until]

    @property
    def signals(self) -> pd.DataFrame:
        s = self._signals
        if s.empty or self.until is None:
            return s
        return s[pd.to_datetime(s["window_start"]) <= self.until]

    @property
    def all_parsed(self) -> pd.DataFrame:
        return self._parsed

    def template_names(self) -> Dict[int, str]:
        return {int(e["event_id"]): e["representative"] for e in self.catalog.get("events", [])}

    def severe_share(self) -> Dict[int, float]:
        return {int(e["event_id"]): float(e["severe_share"]) for e in self.catalog.get("events", [])}

    def trouble(self) -> pd.DataFrame:
        df = self.parsed
        out = df[df["severe"] | df["failure"] | df["warning"] | df["rare"]].copy()
        out["window"] = out[S.COL_TIMESTAMP].dt.floor(f"{self.minutes}min")
        out["is_bad"] = out["severe"] | out["failure"] | out["warning"]
        return out

    def lines(self, ids: List[int]) -> pd.DataFrame:
        df = self._parsed
        return df[df[S.COL_LINE_ID].isin([int(i) for i in ids])]

    def existing_ids(self, ids: List[int]) -> set:
        """Line ids that exist AND are visible at the current horizon."""
        df = self.parsed
        return set(df.loc[df[S.COL_LINE_ID].isin([int(i) for i in ids]), S.COL_LINE_ID].astype(int))

    def evidence_text(self, ids: List[int], limit: int = 8) -> List[str]:
        rows = self.lines(ids[:limit])
        return [f"L{int(r[S.COL_LINE_ID])} | {r[S.COL_TIMESTAMP]} | {r[S.COL_COMPONENT]} | {r[S.COL_LEVEL]} | "
                f"{str(r[S.COL_CONTENT])[:220]}" for _, r in rows.iterrows()]


def file_sha256(path: str | Path) -> str:
    p = Path(path)
    files = sorted(p.rglob("*")) if p.is_dir() else [p]
    h = hashlib.sha256()
    for fp in files:
        if fp.is_file() and not fp.name.startswith("anomaly_label"):
            with open(fp, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
    return h.hexdigest()


def clear_cache() -> None:
    _load.cache_clear()
