"""Fast query and artifact store over processed Parquet and JSON outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import pyarrow.parquet as pq

from logpulse import state as S
from logpulse.config import load_config
from logpulse.runmeta import window_minutes


class EvidenceStore:
    """Provides bounded, structured reads over LogPulse artifacts (never dumps raw logs)."""

    def __init__(self, cfg: dict | None = None):
        self.cfg = cfg or load_config()

    def load_json(self, key: str, default: Any = None) -> Any:
        path = Path(self.cfg["paths"][key])
        if not path.exists():
            return {} if default is None else default
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def load_features(self) -> pd.DataFrame:
        path = Path(self.cfg["paths"]["features"])
        if not path.exists():
            return pd.DataFrame()
        return pd.read_parquet(path)

    def get_error_summary(self, service: Optional[str] = None, window: Optional[str] = None) -> Dict[str, Any]:
        cols = [S.COL_TIMESTAMP, S.COL_COMPONENT, S.COL_MIDPLANE, S.COL_LEVEL, S.COL_ERROR_CODE]
        path = Path(self.cfg["paths"]["parsed"])
        if not path.exists():
            return {"error": "parsed.parquet not found"}
        df = pq.read_table(path, columns=cols).to_pandas()
        if service:
            s_low = service.lower()
            mask = (
                df[S.COL_COMPONENT].astype(str).str.lower().str.contains(s_low, na=False)
                | df[S.COL_MIDPLANE].astype(str).str.lower().str.contains(s_low, na=False)
            )
            df = df[mask]
        if window:
            try:
                t0 = pd.Timestamp(window)
                mins = window_minutes(self.cfg)
                df = df[(df[S.COL_TIMESTAMP] >= t0) & (df[S.COL_TIMESTAMP] < t0 + pd.Timedelta(minutes=mins))]
            except Exception:
                pass
        severe = df[df[S.COL_LEVEL].isin(S.SEVERE_LEVELS)]
        top_codes = severe[S.COL_ERROR_CODE].astype(str)
        top_codes = top_codes[top_codes != ""].value_counts().head(5).to_dict()
        return {
            "service_filter": service or "all",
            "window_filter": window or "all",
            "total_lines": int(len(df)),
            "severe_lines": int(len(severe)),
            "warning_lines": int((df[S.COL_LEVEL] == "WARNING").sum()),
            "error_rate": round(float(len(severe) / max(1, len(df))), 4),
            "top_services": df[S.COL_COMPONENT].astype(str).value_counts().head(5).to_dict(),
            "top_error_codes": {str(k): int(v) for k, v in top_codes.items()},
        }

    def top_templates(self, window: Optional[str] = None, limit: int = 10) -> List[Dict[str, Any]]:
        if window:
            path = Path(self.cfg["paths"]["parsed"])
            if path.exists():
                try:
                    t0 = pd.Timestamp(window)
                    mins = window_minutes(self.cfg)
                    df = pq.read_table(
                        path,
                        columns=[S.COL_TIMESTAMP, S.COL_EVENT_ID, S.COL_LEVEL],
                        filters=[
                            (S.COL_TIMESTAMP, ">=", t0.to_pydatetime()),
                            (S.COL_TIMESTAMP, "<", (t0 + pd.Timedelta(minutes=mins)).to_pydatetime()),
                        ],
                    ).to_pandas()
                    if not df.empty:
                        catalog = self.load_json("templates", {})
                        names = {e["event_id"]: e["representative"] for e in catalog.get("events", [])}
                        vc = df[S.COL_EVENT_ID].value_counts().head(limit)
                        return [
                            {"event_id": int(eid), "template": names.get(int(eid), ""), "count": int(cnt)}
                            for eid, cnt in vc.items()
                        ]
                except Exception:
                    pass
        catalog = self.load_json("templates", {})
        return [
            {
                "event_id": e["event_id"],
                "template": e["representative"],
                "count": e["line_count"],
                "severe_share": e["severe_share"],
            }
            for e in catalog.get("events", [])[:limit]
        ]

    def search_logs(self, keyword: str, limit: int = 15) -> List[str]:
        path = Path(self.cfg["paths"]["parsed"])
        if not path.exists() or not keyword:
            return []
        cols = [S.COL_LINE_ID, S.COL_TIMESTAMP, S.COL_COMPONENT, S.COL_LEVEL, S.COL_TRACE_ID, S.COL_CONTENT]
        df = pq.read_table(path, columns=cols).to_pandas()
        mask = df[S.COL_CONTENT].astype(str).str.contains(keyword, case=False, regex=False, na=False)
        hits = df[mask].head(limit)
        return [
            f"L{r[S.COL_LINE_ID]} | {r[S.COL_TIMESTAMP]} | {r[S.COL_COMPONENT]} | {r[S.COL_LEVEL]} | {r[S.COL_TRACE_ID]} | {str(r[S.COL_CONTENT])[:160]}"
            for _, r in hits.iterrows()
        ]

    def get_lines(self, line_ids: List[int]) -> List[Dict[str, Any]]:
        """Records by line id (at most 20), for citing evidence as L<id>."""
        path = Path(self.cfg["paths"]["parsed"])
        ids = sorted({int(i) for i in line_ids})[:20]
        if not path.exists() or not ids:
            return []
        cols = [S.COL_LINE_ID, S.COL_TIMESTAMP, S.COL_COMPONENT, S.COL_LEVEL, S.COL_ENTITY, S.COL_EVENT_ID, S.COL_CONTENT]
        df = pq.read_table(path, columns=cols, filters=[(S.COL_LINE_ID, "in", ids)]).to_pandas()
        return [
            {"line": f"L{int(r[S.COL_LINE_ID])}", "line_id": int(r[S.COL_LINE_ID]), "timestamp": str(r[S.COL_TIMESTAMP]),
             "service": str(r[S.COL_COMPONENT]), "level": str(r[S.COL_LEVEL]), "entity": str(r[S.COL_ENTITY]),
             "event_id": int(r[S.COL_EVENT_ID]), "content": str(r[S.COL_CONTENT])[:300]}
            for _, r in df.iterrows()
        ]

    def get_signals(self, signal: Optional[str] = None, limit: int = 15) -> List[Dict[str, Any]]:
        path = Path(self.cfg["paths"]["signals"])
        if not path.exists():
            return []
        sig = pd.read_parquet(path)
        if signal:
            sig = sig[sig["signal"] == signal]
        sig = sig.sort_values("strength", ascending=False).head(limit)
        out = []
        for _, r in sig.iterrows():
            d = json.loads(r["detail"])
            out.append({"window_start": str(r["window_start"]), "signal": r["signal"], "strength": float(r["strength"]),
                        "scope": r["scope"], "key": r["key"], "why": d.get("why", ""), "line_ids": d.get("line_ids", [])[:5]})
        return out
