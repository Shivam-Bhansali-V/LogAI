"""Variable masking, numeric parameter extraction and entity extraction.

Masks follow Team B's Drain3 setup (token-boundary aware, so "R02-M1-N0" or
"0x1f" are masked as one token instead of being split into numbers), extended
with generic entities seen across LogHub systems: UUIDs, HDFS block ids, IPs,
BGL hardware locations and "node-123" style host names.

The same patterns are used for three things:
  * clean_messages(): the text Drain3 mines templates from
  * extract_params(): the numbers in each line, in template order, so the
    detector can find abnormal durations/sizes per template
  * extract_entities(): the first concrete entity a line talks about
"""

from __future__ import annotations

import re

import pandas as pd

_B = r"(?:(?<=[^A-Za-z0-9])|^)"  # token start boundary
_E = r"(?:(?=[^A-Za-z0-9])|$)"  # token end boundary

UUID_RE = r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
BLK_RE = r"blk_-?\d+"
LOC_RE = r"R[0-9A-F]{2}(?:-M\d(?:-(?:N[0-9A-Fa-f]|L\d|S)(?:-[CI]:J\d+-U\d+|-U\d+-[A-Z])?)?)?"
IP_RE = r"(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?"
HOST_RE = r"(?:node|host|dn|tbird|an|bn|cn)-?\d+"
NUM_RE = r"[-+]?\d+(?:\.\d+)?"

# Order matters: specific entities first, bare numbers last.
MASKS: list[tuple[str, str]] = [
    (UUID_RE, "<UUID>"),
    (BLK_RE, "<BLK>"),
    (r"core\.\d+", "<CORE>"),
    (_B + LOC_RE + _E, "<LOC>"),
    (_B + IP_RE + _E, "<IP>"),
    (_B + r"0x[0-9a-fA-F]+" + _E, "<HEX>"),
    # bare hex >= 8 chars containing both a letter and a digit (keeps plain numbers intact)
    (_B + r"(?=[0-9a-fA-F]*[a-fA-F])(?=[0-9a-fA-F]*\d)[0-9a-fA-F]{8,}" + _E, "<HEX>"),
    (_B + NUM_RE + _E, "<NUM>"),
    (r"\s+", " "),
]

_NUM_TOKEN_RE = re.compile(_B + NUM_RE + _E)
_ENTITY_RES = [
    ("vm", re.compile(UUID_RE)),
    ("block", re.compile(BLK_RE)),
    ("location", re.compile(_B + LOC_RE + _E)),
    ("ip", re.compile(_B + r"(?:\d{1,3}\.){3}\d{1,3}" + _E)),
    ("host", re.compile(_B + HOST_RE + _E, re.IGNORECASE)),
]
_PRE_NUM_MASKS = [(re.compile(p), r) for p, r in MASKS[:-2]]


def clean_messages(series: pd.Series) -> pd.Series:
    """Replace variable tokens with placeholders so Drain3 groups by constant text."""
    out = series.astype(str)
    for pattern, replacement in MASKS:
        out = out.str.replace(pattern, replacement, regex=True)
    return out.str.strip()


def _params_of(message: str) -> str:
    text = message
    for rx, repl in _PRE_NUM_MASKS:
        text = rx.sub(repl, text)
    return "|".join(m.group(0) for m in _NUM_TOKEN_RE.finditer(text))[:256]


def extract_params(series: pd.Series) -> pd.Series:
    """'v1|v2|...' of the numbers in each line, in the order <NUM> appears in its template."""
    return series.astype(str).map(_params_of)


def _entity_of(message: str) -> str:
    for kind, rx in _ENTITY_RES:
        m = rx.search(message)
        if m:
            value = m.group(0)
            if kind == "vm":
                value = value.lower()
            return f"{kind}:{value}"
    return ""


def extract_entities(series: pd.Series) -> pd.Series:
    """First concrete entity a line names (VM uuid, block id, BGL location, IP, host)."""
    return series.astype(str).map(_entity_of)
