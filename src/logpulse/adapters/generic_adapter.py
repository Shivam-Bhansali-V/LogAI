"""Config-driven regex adapter + universal auto-detect adapter (JSONL, any text layout).

The universal adapter never invents timestamps. The reader sniffs one
timestamp layout per file (adapters/sniffer.py) and passes it in
dataset_meta["_ts_layout"]:
  * lines where the layout matches start a new record,
  * lines without a timestamp are continuation lines (stack traces) and are
    joined onto the record above,
  * with no layout at all the file runs in sequence mode: timestamps stay
    NaT and the reader orders records by position.
"""

from __future__ import annotations

import json
import re
from typing import Iterable, Tuple

import pandas as pd

from logpulse.adapters.base import finalize_frame
from logpulse.adapters.sniffer import LAYOUT_BY_NAME, parse_ts
from logpulse import state as S

LEVEL_UPPER_RE = re.compile(r"\b(FATAL|CRITICAL|SEVERE|ERROR|ERR|WARN|WARNING|INFO|DEBUG|NOTICE|TRACE)\b")
LEVEL_BRACKET_RE = re.compile(r"\[(emerg|alert|crit|error|warn|warning|notice|info|debug)\]", re.IGNORECASE)
LEVEL_WORD_RE = re.compile(r"^\s*,?\s*(Info|Warning|Error|Critical|Verbose)\b")
LEVEL_LETTER_RE = re.compile(r"^\s*(?:\d+\s+){1,2}([VDIWEF])\s")

COMPONENT_RULES = [
    re.compile(r"^\s*\|?\s*([A-Za-z][\w.\-]{0,40})\|"),  # pipe separated (HealthApp style)
    re.compile(r"\b([A-Za-z_][\w$]*)@\d+\]"),  # java thread@line] (ZooKeeper style)
    re.compile(r"^\s*,?\s*(?:Info|Warning|Error|Critical)\s+(\w+)\s"),  # Windows CBS style
    re.compile(r"(?:^|\s)([A-Za-z][\w.\-()$/]{1,80}?)(?:\[\d+\])?:\s"),  # syslog / java logger "name:"
    re.compile(r"^\s*(\S+)\s+-\s"),  # "program - message" (Proxifier style)
    re.compile(r"\[(?!(?:emerg|alert|crit|error|warn|warning|notice|info|debug)\])([A-Za-z][A-Za-z0-9_.-]{1,32})\]", re.IGNORECASE),
]
TRACE_RE = re.compile(
    r"\b(?:req-[0-9a-f-]+|blk_-?\d+|trace[_-]?id[=:]\s*[A-Za-z0-9-]+|tx[_-]?[0-9a-f]+|application_\d+_\d+|container_\d+(?:_\d+)+)\b",
    re.IGNORECASE,
)
TRACE_GROUP_RE = re.compile(f"({TRACE_RE.pattern})", re.IGNORECASE)
# LogHub "label epoch yyyy.mm.dd ..." prefix (BGL, Thunderbird). The label token is ground truth:
# it is moved to the label column (read only by scripts/evaluate.py) and stripped from the message.
LOGHUB_LABEL_PREFIX_RE = re.compile(r"^(?P<label>-|[A-Z][A-Za-z_]*)\s+(?=\d{10}\s+\d{4}\.\d{2}\.\d{2}\s)")

COLUMNS = [
    S.COL_LABEL,
    S.COL_IS_ALERT,
    S.COL_TIMESTAMP,
    S.COL_NODE,
    S.COL_RACK,
    S.COL_MIDPLANE,
    S.COL_COMPONENT,
    S.COL_LEVEL,
    S.COL_TRACE_ID,
    S.COL_CONTENT,
]
RAW_COLUMNS = [c if c != S.COL_TIMESTAMP else "raw_ts" for c in COLUMNS]


def _parse_timestamps(series: pd.Series, ts_format: str | None = None, default_year: int | None = None) -> pd.Series:
    if ts_format == "epoch":
        num = pd.to_numeric(series, errors="coerce")
        return pd.to_datetime(num, unit="s", errors="coerce")
    if ts_format:
        s = series.astype(str)
        if default_year and "%Y" not in ts_format and "%y" not in ts_format:
            s = f"{default_year} " + s
            fmt = f"%Y {ts_format}"
        else:
            fmt = ts_format
        parsed = pd.to_datetime(s, format=fmt, errors="coerce")
        if parsed.notna().any():
            return parsed
    return pd.to_datetime(series, errors="coerce")


def parse_regex_lines(lines: Iterable[str], parser_cfg: dict) -> Tuple[pd.DataFrame, int]:
    """Parse any log format specified in config/datasets.yaml via named regex groups."""
    pattern_str = parser_cfg.get("pattern", "")
    if not pattern_str:
        return parse_generic_lines(lines)

    compiled = re.compile(pattern_str)
    default_comp = parser_cfg.get("default_component", "app")
    rows = []
    bad = 0

    for raw in lines:
        line = raw.rstrip("\r\n")
        if not line:
            continue
        m = compiled.match(line)
        if not m:
            if rows:  # continuation line of the previous record
                rows[-1] = rows[-1][:-1] + (rows[-1][-1] + "\n" + line.strip(),)
            else:
                bad += 1
            continue
        gd = m.groupdict()
        lbl = (gd.get("label") or "-").strip()
        is_alert = lbl not in ("-", "Normal", "normal", "0", "")
        comp = (gd.get("component") or default_comp).strip()
        node = (gd.get("node") or comp).strip()
        lvl = (gd.get("level") or "").strip()
        content = (gd.get("content") or line).strip()
        trace_m = TRACE_RE.search(content)
        trace_id = trace_m.group(0) if trace_m else node
        service_group = comp.split(".")[0] if "." in comp else comp
        rows.append((lbl, is_alert, gd.get("timestamp", ""), node, "cluster", service_group, comp, lvl, trace_id, content))

    df = pd.DataFrame(rows, columns=RAW_COLUMNS)
    if df.empty:
        return finalize_frame(df), bad

    df[S.COL_TIMESTAMP] = _parse_timestamps(
        df["raw_ts"],
        ts_format=parser_cfg.get("ts_format"),
        default_year=parser_cfg.get("default_year"),
    )
    missing = df[S.COL_TIMESTAMP].isna()
    bad += int(missing.sum())
    df = df[~missing].drop(columns="raw_ts")
    return finalize_frame(df), bad


def _level_of(text: str) -> str:
    for rx in (LEVEL_LETTER_RE, LEVEL_WORD_RE, LEVEL_BRACKET_RE, LEVEL_UPPER_RE):
        m = rx.search(text)
        if m:
            return m.group(1).upper()
    return ""


def _component_of(text: str) -> str:
    for rx in COMPONENT_RULES:
        m = rx.search(text)
        if m:
            comp = m.group(1).strip()
            if comp and not comp.isdigit():
                return comp
    return "app"


def _json_records(lines: list[str]) -> pd.DataFrame:
    rows = []
    for line in lines:
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            if rows:
                rows[-1][-1] += "\n" + line
            continue
        if not isinstance(obj, dict):
            continue
        ts_val = obj.get("timestamp") or obj.get("time") or obj.get("ts") or obj.get("@timestamp") or obj.get("date")
        lvl = str(obj.get("level") or obj.get("severity") or obj.get("loglevel") or "")
        comp = str(obj.get("service") or obj.get("component") or obj.get("logger") or obj.get("app") or "app")
        node = str(obj.get("host") or obj.get("hostname") or obj.get("node") or comp)
        trace_id = str(obj.get("trace_id") or obj.get("request_id") or obj.get("traceId") or "")
        content = str(obj.get("message") or obj.get("msg") or obj.get("log") or line)
        lbl = str(obj.get("label", "-"))
        is_alert = lbl not in ("-", "Normal", "normal", "0", "False", "false", "")
        rows.append([lbl, is_alert, ts_val, node, "cluster", comp, comp, lvl, trace_id, content])
    df = pd.DataFrame(rows, columns=RAW_COLUMNS)
    if df.empty:
        return df
    if pd.api.types.is_numeric_dtype(df["raw_ts"]):
        unit = "ms" if df["raw_ts"].median() > 1e11 else "s"
        df[S.COL_TIMESTAMP] = pd.to_datetime(df["raw_ts"], unit=unit, errors="coerce")
    else:
        df[S.COL_TIMESTAMP] = pd.to_datetime(
            df["raw_ts"].astype("string"), errors="coerce", utc=True, format="mixed"
        ).dt.tz_localize(None)
    return df.drop(columns="raw_ts")


def parse_generic_lines(lines: Iterable[str], dataset_meta: dict | None = None) -> Tuple[pd.DataFrame, int]:
    """Universal parser for JSONL or arbitrary text logs (see module docstring)."""
    meta = dataset_meta or {}
    raw = [ln.rstrip("\r\n") for ln in lines]
    raw = [ln for ln in raw if ln.strip()]
    if not raw:
        return finalize_frame(pd.DataFrame(columns=COLUMNS)), 0

    if meta.get("_json_lines") or (meta.get("_json_lines") is None and raw[0].lstrip().startswith("{")):
        return finalize_frame(_json_records(raw)), 0

    s = pd.Series(raw, dtype="string")
    pref = s.str.extract(LOGHUB_LABEL_PREFIX_RE)["label"]
    has_pref = pref.notna()
    labels = pref.fillna("-")
    body = s.where(~has_pref, s.str.replace(LOGHUB_LABEL_PREFIX_RE, "", n=1, regex=True))

    layout = LAYOUT_BY_NAME.get(meta.get("_ts_layout") or "")
    if layout is not None:
        ts = parse_ts(body.str.extract(layout.pattern, expand=False), layout)
        starts = ts.notna()
        if not starts.iloc[0]:
            starts.iloc[0] = True  # leading orphan lines form their own record (time filled by reader)
        rec = starts.cumsum()
        remainder = body.str.replace(layout.pattern, " ", n=1, regex=True).str.strip()
    else:
        ts = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
        rec = pd.Series(range(1, len(s) + 1), index=s.index)
        remainder = body.str.strip()

    grouped = pd.DataFrame({"rec": rec, "ts": ts, "body": body.str.strip(), "rem": remainder, "label": labels})
    first = grouped.groupby("rec", sort=True).first()
    joined = grouped.groupby("rec", sort=True)["body"].agg("\n".join)

    head = first["rem"].astype(str)
    comps = head.map(_component_of)
    out = pd.DataFrame({
        S.COL_LABEL: first["label"].astype(str),
        S.COL_IS_ALERT: first["label"].astype(str) != "-",
        S.COL_TIMESTAMP: first["ts"],
        S.COL_NODE: comps,
        S.COL_RACK: "cluster",
        S.COL_MIDPLANE: comps,
        S.COL_COMPONENT: comps,
        S.COL_LEVEL: head.map(_level_of),
        S.COL_TRACE_ID: joined.astype(str).str.extract(TRACE_GROUP_RE, expand=False).fillna(""),
        S.COL_CONTENT: joined.astype(str).str.slice(0, 4000),
    }).reset_index(drop=True)
    return finalize_frame(out), 0
