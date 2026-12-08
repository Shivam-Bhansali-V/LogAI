"""Plain-code Verifier: checks every factual claim in an Advisor answer. No LLM.

Claims extracted per sentence:
  line_id    L123, line 123, line_id 123     -> must exist in parsed.parquet
  number     counts, %, minutes, scores      -> must appear in a tool output the LLM saw
                                                (ints exact, floats +-1 % or rounding, % vs fraction)
  timestamp  2017-05-16 00:00:12             -> must lie inside the run's time range
  service    dotted/backticked identifiers   -> must be a parsed.parquet component (or named in a tool output)
  template   E12, event 12, template 12      -> must be an event/template id in templates.json
A sentence with any unsupported claim is dropped from verified_answer, and confidence
falls by 0.1 per unsupported claim (floor 0.2). Writes <run>/verification.json.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

from logpulse import state as S
from logpulse.runmeta import window_minutes

LINE_RE = re.compile(r"\b(?:L|line(?:_id)?\s*#?\s*)(\d+)\b", re.IGNORECASE)
TEMPLATE_RE = re.compile(r"\b(?:E|event\s*(?:id\s*)?#?|template\s*(?:id\s*)?#?)(\d+)\b", re.IGNORECASE)
TS_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?)?")
NUM_RE = re.compile(r"(?<![\w.:/-])(\d+(?:\.\d+)?)(%?)(?![\w:/])")
SERVICE_RE = re.compile(r"`([^`\s]{2,80})`|\b([A-Za-z_][\w$-]*(?:\.[A-Za-z_][\w$-]*)+)\b")
SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9*(\[-])|\n+")
FILE_EXT = (".py", ".json", ".parquet", ".log", ".csv", ".md", ".txt", ".yaml", ".html")


def _numbers(blob: str) -> list[float]:
    return [float(x) for x, _ in NUM_RE.findall(blob)]


def _number_ok(text: str, pct: str, pool: list[float]) -> bool:
    v = float(text)
    cands = {v, v / 100} if pct else {v, v * 100 if v <= 1 else v}
    decimals = len(text.split(".")[1]) if "." in text else 0
    for c in cands:
        for n in pool:
            if "." not in text and not pct:
                if c == n or round(n) == c:
                    return True
            elif abs(c - n) <= max(0.01 * abs(n), 0.5 * 10 ** -decimals):
                return True
    return False


def _run_facts(cfg: dict) -> dict[str, Any]:
    df = pq.read_table(cfg["paths"]["parsed"], columns=[S.COL_TIMESTAMP, S.COL_COMPONENT]).to_pandas()
    # window bounds may end up to one window after the last record
    facts = {"components": set(df[S.COL_COMPONENT].astype(str)), "t_min": df[S.COL_TIMESTAMP].min(),
             "t_max": df[S.COL_TIMESTAMP].max() + pd.Timedelta(minutes=window_minutes(cfg))}
    del df
    ids: set[int] = set()
    tpath = Path(cfg["paths"]["templates"])
    if tpath.exists():
        cat = json.loads(tpath.read_text(encoding="utf-8"))
        ids |= {int(e["event_id"]) for e in cat.get("events", [])}
        ids |= {int(t["template_id"]) for t in cat.get("templates", [])}
    facts["template_ids"] = ids
    return facts


def _existing_lines(cfg: dict, ids: set[int]) -> set[int]:
    if not ids:
        return set()
    t = pq.read_table(cfg["paths"]["parsed"], columns=[S.COL_LINE_ID], filters=[(S.COL_LINE_ID, "in", sorted(ids))])
    return set(t.column(0).to_pylist())


def _claim(sent: str, kind: str, value: Any, ok: bool, why_ok: str, why_bad: str) -> dict:
    return {"text": sent[:200], "kind": kind, "value": value, "status": "supported" if ok else "unsupported",
            "reason": why_ok if ok else why_bad}


def verify_answer(answer: str, tool_calls: list[dict], cfg: dict, base_confidence: float = 0.8) -> dict:
    blob = json.dumps([c.get("output") for c in tool_calls], default=str)
    pool = _numbers(blob)
    facts = _run_facts(cfg)
    known_lines = _existing_lines(cfg, {int(m) for m in LINE_RE.findall(answer)})
    comps_lower = {c.lower() for c in facts["components"]}
    blob_lower = blob.lower()

    claims: list[dict] = []
    kept: list[str] = []
    for sent in [s for s in SENT_RE.split(answer) if s.strip()]:
        n_before = len(claims)
        lines = LINE_RE.findall(sent)
        for m in lines:
            claims.append(_claim(sent, "line_id", int(m), int(m) in known_lines, "line id exists in parsed.parquet", "no such line id"))
        tpls = TEMPLATE_RE.findall(sent)
        for m in tpls:
            claims.append(_claim(sent, "template", int(m), int(m) in facts["template_ids"], "template/event id exists", "unknown template/event id"))
        for ts in TS_RE.findall(sent):
            try:
                t = pd.Timestamp(ts)
                ok = facts["t_min"].floor("D") <= t <= facts["t_max"].ceil("D") if len(ts) == 10 else facts["t_min"] <= t <= facts["t_max"]
            except ValueError:
                ok = False
            claims.append(_claim(sent, "timestamp", ts, bool(ok), "inside the run's time range", "outside the run's time range"))
        for a, b in SERVICE_RE.findall(TS_RE.sub(" ", sent)):
            name = (a or b).strip(".,;:()")
            low = name.lower()
            if not name or low.endswith(FILE_EXT) or low.startswith(("http", "logpulse.")) or re.fullmatch(r"[\d.]+", name):
                continue
            if a and low not in comps_lower and not re.search(r"[.]", name):
                continue  # plain backticked words (e.g. `High`) are not service claims
            ok = low in comps_lower or low in blob_lower
            claims.append(_claim(sent, "service", name, ok, "known component", "not a component in this log"))
        skip = set(lines) | set(tpls)
        for x, pct in NUM_RE.findall(TS_RE.sub(" ", sent)):
            if x in skip or (not pct and "." not in x and len(x) == 4 and 1970 <= int(x) <= 2100):
                continue
            claims.append(_claim(sent, "number", x + pct, _number_ok(x, pct, pool), "found in tool outputs", "not in any tool output"))
        if all(c["status"] == "supported" for c in claims[n_before:]):
            kept.append(sent.strip())

    dropped = sum(c["status"] == "unsupported" for c in claims)
    result = {
        "checked_at": datetime.now().isoformat(timespec="seconds"),
        "answer_source": "llm" if any(c.get("tool", "").startswith("get_") for c in tool_calls) else "pipeline",
        "claims": claims,
        "dropped": int(dropped),
        "confidence_before": base_confidence,
        "confidence_after": round(max(0.2, base_confidence - 0.1 * dropped), 2),
        "verified_answer": "\n".join(kept),
    }
    with open(cfg["paths"]["verification"], "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, default=str)
    return result
