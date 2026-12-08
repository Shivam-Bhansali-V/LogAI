"""Ground truth for offline evaluation. The ONLY place (with scripts/evaluate.py) that reads labels.

truth_frame() returns one row per record: line_id, timestamp, abnormal (bool).
group_incidents() turns abnormal records into incidents: a gap > `gap` starts a new one.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from logpulse import state as S

UUID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
DEFAULT_LABEL_FILES = {
    "openstack": ["data/raw/openstack/anomaly_labels.txt"],
    "hdfs": ["data/raw/hdfs/anomaly_label.csv", "data/raw/hdfs/anomaly_label_synthetic.csv"],
}


def detect_dataset(run: Path) -> str:
    meta_path = run / "run_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    hint = f"{meta.get('adapter', '')} {meta.get('source', '')}".lower()
    for name in ("thunderbird", "openstack", "hdfs", "bgl"):
        if name in hint:
            return name
    return "bgl"


def _label_file(dataset: str, raw: str | None, root: Path) -> Path | None:
    if raw:
        p = Path(raw)
        if p.is_file():
            return p
        return next((p / n for n in ("anomaly_labels.txt", "anomaly_label.csv") if (p / n).exists()), None)
    for rel in DEFAULT_LABEL_FILES.get(dataset, []):
        if (root / rel).exists():
            return root / rel
    return None


def truth_frame(run: Path, dataset: str, raw: str | None = None, root: Path = Path(".")) -> pd.DataFrame:
    if dataset in ("bgl", "thunderbird"):
        lab = pd.read_parquet(run / "labels.parquet", columns=[S.COL_LINE_ID, S.COL_TIMESTAMP, S.COL_IS_ALERT])
        return lab.rename(columns={S.COL_IS_ALERT: "abnormal"})

    src = _label_file(dataset, raw, root)
    if src is None:
        raise FileNotFoundError(f"no label file for {dataset}; pass --raw")
    cols = [S.COL_LINE_ID, S.COL_TIMESTAMP, S.COL_ENTITY, S.COL_TRACE_ID]
    if dataset == "openstack":
        bad = set(UUID_RE.findall(src.read_text(encoding="utf-8").lower()))
        df = pq.read_table(run / "parsed.parquet", columns=cols + [S.COL_CONTENT]).to_pandas()
        found = df[S.COL_CONTENT].astype(str).str.lower().str.findall(UUID_RE)
        df["abnormal"] = (
            df[S.COL_ENTITY].astype(str).str.removeprefix("vm:").isin(bad)
            | df[S.COL_TRACE_ID].astype(str).str.lower().isin(bad)
            | found.map(lambda xs: any(x in bad for x in xs))
        )
    else:  # hdfs
        lab = pd.read_csv(src)
        is_bad = lab["Label"].astype(str).str.lower().isin(["anomaly", "abnormal", "1"])
        bad = set(lab.loc[is_bad, "BlockId"].astype(str))
        df = pq.read_table(run / "parsed.parquet", columns=cols).to_pandas()
        df["abnormal"] = df[S.COL_ENTITY].astype(str).str.removeprefix("block:").isin(bad) | df[S.COL_TRACE_ID].astype(str).isin(bad)
    return df[[S.COL_LINE_ID, S.COL_TIMESTAMP, "abnormal"]]


def group_incidents(truth: pd.DataFrame, gap: pd.Timedelta) -> list[dict]:
    t = truth.loc[truth["abnormal"], S.COL_TIMESTAMP].dropna().sort_values()
    if t.empty:
        return []
    out = []
    for _, g in t.groupby((t.diff() > gap).cumsum()):
        out.append({"start": g.iloc[0], "end": g.iloc[-1], "lines": int(len(g))})
    return out
