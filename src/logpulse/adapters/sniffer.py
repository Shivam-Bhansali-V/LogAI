"""Per-file timestamp format sniffer.

Tries a list of known timestamp layouts on a sample of lines and keeps the one
that parses the most lines. Nothing is ever invented: if no layout parses at
least MIN_HIT_RATE of the sample, the file runs in *sequence mode* (records
are ordered by position, and the run metadata says so).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Optional

import pandas as pd

MIN_HIT_RATE = 0.3
ASSUMED_YEAR = 2000  # used only for layouts without a year; flagged in run metadata


@dataclass(frozen=True)
class TsLayout:
    name: str
    pattern: str
    fmt: Optional[str]  # strptime format; None = pandas inference; "epoch" = unix seconds
    has_year: bool = True

    @property
    def regex(self) -> re.Pattern:
        return re.compile(self.pattern)


LAYOUTS: list[TsLayout] = [
    TsLayout("bgl_fulltime", r"(?P<ts>\d{4}-\d{2}-\d{2}-\d{2}\.\d{2}\.\d{2}\.\d{6})", "%Y-%m-%d-%H.%M.%S.%f"),
    TsLayout("iso", r"(?P<ts>\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d{1,9})?(?:Z|[+-]\d{2}:?\d{2})?)", None),
    TsLayout("iso_slash", r"(?P<ts>\d{4}/\d{2}/\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d{1,9})?)", None),
    TsLayout("healthapp", r"(?P<ts>\d{8}-\d{1,2}:\d{1,2}:\d{1,2}:\d{1,3})", "%Y%m%d-%H:%M:%S:%f"),
    TsLayout("apache", r"\[(?P<ts>[A-Z][a-z]{2} [A-Z][a-z]{2} \d{2} \d{2}:\d{2}:\d{2} \d{4})\]", "%a %b %d %H:%M:%S %Y"),
    TsLayout("yy_slash", r"^(?P<ts>\d{2}/\d{2}/\d{2} \d{2}:\d{2}:\d{2})", "%y/%m/%d %H:%M:%S"),
    TsLayout("hdfs", r"^(?P<ts>\d{6} \d{6})\b", "%y%m%d %H%M%S"),
    TsLayout("epoch", r"(?<![\d.])(?P<ts>1[0-9]{9})(?![\d.])", "epoch"),
    TsLayout("syslog", r"(?P<ts>[A-Z][a-z]{2}\s+\d{1,2} \d{2}:\d{2}:\d{2})", "%b %d %H:%M:%S", has_year=False),
    TsLayout("android", r"^(?P<ts>\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d{3})", "%m-%d %H:%M:%S.%f", has_year=False),
    TsLayout("proxifier", r"^\[(?P<ts>\d{2}\.\d{2} \d{2}:\d{2}:\d{2})\]", "%m.%d %H:%M:%S", has_year=False),
]

LAYOUT_BY_NAME = {lay.name: lay for lay in LAYOUTS}


def parse_ts(raw: pd.Series, layout: TsLayout) -> pd.Series:
    """Parse extracted timestamp strings with one layout (NaT where it fails)."""
    s = raw.astype("string")
    if layout.fmt == "epoch":
        num = pd.to_numeric(s, errors="coerce")
        num = num.where((num > 946684800) & (num < 2000000000))  # 2000..2033
        return pd.to_datetime(num, unit="s", errors="coerce")
    if layout.fmt is None:
        out = pd.to_datetime(s.str.replace(",", ".", regex=False), errors="coerce", utc=True, format="mixed")
        return out.dt.tz_localize(None)
    if not layout.has_year:
        s = f"{ASSUMED_YEAR} " + s.str.replace(r"\s+", " ", regex=True)
        return pd.to_datetime(s, format=f"%Y {layout.fmt}", errors="coerce")
    return pd.to_datetime(s, format=layout.fmt, errors="coerce")


def extract_ts(lines: pd.Series, layout: TsLayout) -> pd.Series:
    return parse_ts(lines.str.extract(layout.pattern, expand=False), layout)


def sniff_layout(sample: Iterable[str]) -> tuple[Optional[TsLayout], float]:
    """Return the layout that parses the largest share of sample lines, and that share."""
    lines = pd.Series([ln.rstrip("\r\n") for ln in sample if ln and ln.strip()], dtype="string")
    if lines.empty:
        return None, 0.0
    best, best_rate = None, 0.0
    for layout in LAYOUTS:
        rate = float(extract_ts(lines, layout).notna().mean())
        if rate > best_rate + 1e-9:
            best, best_rate = layout, rate
    if best_rate < MIN_HIT_RATE:
        return None, best_rate
    return best, round(best_rate, 3)
