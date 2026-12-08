"""Base log adapter interface, shared normalizers, and auto-detection router."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable, Tuple

import pandas as pd

from logpulse import state as S

STANDARD_COLUMNS = [
    S.COL_LABEL,
    S.COL_IS_ALERT,
    S.COL_TIMESTAMP,
    S.COL_NODE,
    S.COL_RACK,
    S.COL_MIDPLANE,
    S.COL_COMPONENT,
    S.COL_LEVEL,
    S.COL_TRACE_ID,
    S.COL_ERROR_CODE,
    S.COL_CONTENT,
]

_LEVEL_MAP = {
    "V": "DEBUG",
    "D": "DEBUG",
    "DEBUG": "DEBUG",
    "TRACE": "DEBUG",
    "I": "INFO",
    "INFO": "INFO",
    "NOTICE": "INFO",
    "W": "WARNING",
    "WARN": "WARNING",
    "WARNING": "WARNING",
    "E": "ERROR",
    "ERR": "ERROR",
    "ERROR": "ERROR",
    "SEVERE": "SEVERE",
    "F": "FATAL",
    "FATAL": "FATAL",
    "CRIT": "FATAL",
    "CRITICAL": "FATAL",
    "ALERT": "FATAL",
    "EMERG": "FATAL",
    "FAILURE": "FATAL",
}

_ERR_CONTENT_RE = re.compile(
    r"\b(?:fatal|panic|segfault|outofmemory|timeout|timed out|exception|corrupt|unreachable|refused|failure)\b",
    re.IGNORECASE,
)
_WARN_CONTENT_RE = re.compile(
    r"\b(?:warn|warning|retry|retrying|slow|degraded|threshold|authentication failure|reset by peer)\b",
    re.IGNORECASE,
)
_ERR_CODE_RE = re.compile(
    r"(?:status:\s*(\d{3})|errno[=:\s]+(-?\d+)|([A-Z][A-Za-z0-9]*(?:Exception|Error))|\b([A-Z]+_[A-Z0-9_]+)\b)"
)


def normalize_levels(levels: pd.Series, contents: pd.Series) -> pd.Series:
    """Normalize diverse log severity strings and infer severity from message text if missing."""
    norm = levels.astype(str).str.strip().str.upper().map(_LEVEL_MAP).fillna("")
    missing = norm == ""
    if missing.any():
        c = contents[missing].astype(str)
        inferred = pd.Series("INFO", index=c.index)
        inferred[c.str.contains(_WARN_CONTENT_RE, na=False)] = "WARNING"
        inferred[c.str.contains(_ERR_CONTENT_RE, na=False)] = "ERROR"
        norm.loc[missing] = inferred
    return norm


def extract_error_codes(contents: pd.Series) -> pd.Series:
    """Extract exception class, HTTP status >= 400, or errno from message text."""
    extracted = contents.astype(str).str.extract(_ERR_CODE_RE)
    out = pd.Series("", index=contents.index, dtype=object)
    for col in extracted.columns:
        val = extracted[col].fillna("")
        out = out.where(out != "", val)
    # Only keep HTTP status if >= 400
    is_num = out.str.fullmatch(r"\d{3}")
    out = out.where(~is_num | (pd.to_numeric(out, errors="coerce").fillna(0) >= 400), "")
    return out


def finalize_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure every adapter produces the exact standardized column schema."""
    if df.empty:
        return pd.DataFrame(columns=STANDARD_COLUMNS)
    for col, default in [
        (S.COL_LABEL, "-"),
        (S.COL_IS_ALERT, False),
        (S.COL_NODE, "node-01"),
        (S.COL_RACK, "cluster"),
        (S.COL_MIDPLANE, "default"),
        (S.COL_COMPONENT, "system"),
        (S.COL_LEVEL, "INFO"),
        (S.COL_TRACE_ID, ""),
        (S.COL_ERROR_CODE, ""),
        (S.COL_CONTENT, ""),
    ]:
        if col not in df.columns:
            df[col] = default
    df[S.COL_LEVEL] = normalize_levels(df[S.COL_LEVEL], df[S.COL_CONTENT])
    empty_code = df[S.COL_ERROR_CODE].astype(str).str.strip() == ""
    if empty_code.any():
        df.loc[empty_code, S.COL_ERROR_CODE] = extract_error_codes(df.loc[empty_code, S.COL_CONTENT])
    df[S.COL_IS_ALERT] = df[S.COL_IS_ALERT].astype(bool)
    return df[STANDARD_COLUMNS].reset_index(drop=True)


def auto_detect_adapter(path: Path) -> str:
    """Inspect a log file or directory and return the best matching adapter name."""
    if path.is_dir():
        names = [p.name.lower() for p in path.iterdir() if p.is_file()]
        if any("openstack" in n for n in names):
            return "openstack"
        return "generic"

    sample_lines: list[str] = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for _ in range(25):
            line = f.readline()
            if not line:
                break
            if line.strip():
                sample_lines.append(line.strip())

    if not sample_lines:
        return "generic"
    sample = "\n".join(sample_lines)
    first = sample_lines[0]

    if first.startswith("{") and first.endswith("}"):
        return "generic"
    if re.search(r"\bR\d+-M\d+", sample) and ("RAS" in sample or "KERNEL" in sample or "APP" in sample):
        return "bgl"
    if re.search(r"^\d{6}\s+\d{6}\s+\d+\s+(INFO|WARN|ERROR|FATAL)\s+dfs\.", sample, re.MULTILINE):
        return "hdfs"
    if "nova." in sample or re.search(r"\[req-[0-9a-f-]+", sample):
        return "openstack"
    return "generic"


def parse_with_adapter(
    lines: Iterable[str],
    adapter_name: str,
    dataset_meta: dict | None = None,
) -> Tuple[pd.DataFrame, int]:
    """Dispatch raw log lines to the selected adapter and return standardized DataFrame."""
    if adapter_name == "bgl":
        from logpulse.adapters.bgl_adapter import parse_lines
        return parse_lines(lines)
    if adapter_name == "hdfs":
        from logpulse.adapters.hdfs_adapter import parse_lines
        return parse_lines(lines, dataset_meta=dataset_meta)
    if adapter_name == "openstack":
        from logpulse.adapters.openstack_adapter import parse_lines
        return parse_lines(lines, dataset_meta=dataset_meta)
    if adapter_name == "regex":
        from logpulse.adapters.generic_adapter import parse_regex_lines
        return parse_regex_lines(lines, parser_cfg=(dataset_meta or {}).get("parser", {}))

    from logpulse.adapters.generic_adapter import parse_generic_lines
    return parse_generic_lines(lines, dataset_meta=dataset_meta)
