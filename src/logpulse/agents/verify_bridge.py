"""Verifier hook used by the Advisor and the LangGraph "verify" node.

The real Verifier is logpulse.verify.verifier.verify_answer (laptop B, branch
feat/eval-ops). Until it is merged, a minimal stand-in with the same signature
and the same verification.json shape (docs/CONTRACT.md) checks cited line ids
and numbers, so the pipeline and API already work end to end.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from typing import Any

import pyarrow.parquet as pq

from logpulse import state as S

LINE_RE = re.compile(r"\b(?:L|line(?:_id)?\s*)(\d+)\b", re.IGNORECASE)
NUM_RE = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)(%?)(?![\w.])")
SENT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
TS_RE = re.compile(r"\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?)?")


def _stub_verify_answer(answer: str, tool_calls: list[dict], cfg: dict, base_confidence: float = 0.8) -> dict:
    blob = json.dumps([c.get("output") for c in tool_calls], default=str)
    ids = {int(m) for m in LINE_RE.findall(answer)}
    known: set[int] = set()
    if ids:
        t = pq.read_table(cfg["paths"]["parsed"], columns=[S.COL_LINE_ID], filters=[(S.COL_LINE_ID, "in", sorted(ids))])
        known = set(t.column(0).to_pylist())
    nums_in_tools = {float(x) for x, _ in NUM_RE.findall(blob)}

    claims, kept, dropped = [], [], 0
    for sent in [s for s in SENT_RE.split(answer) if s.strip()]:
        bad = False
        for m in LINE_RE.findall(sent):
            ok = int(m) in known
            claims.append({"text": sent[:200], "kind": "line_id", "value": int(m),
                           "status": "supported" if ok else "unsupported",
                           "reason": "line id exists in parsed.parquet" if ok else "no such line id"})
            bad |= not ok
        line_nums = set(LINE_RE.findall(sent))
        for x, pct in NUM_RE.findall(TS_RE.sub(" ", sent)):
            if x in line_nums or ("." not in x and len(x) == 4 and 1990 <= int(x) <= 2100):
                continue  # line ids are checked above; bare years are timestamps
            v = float(x)
            cands = {v, v / 100} if pct else {v}
            ok = any(abs(c - n) <= max(1e-9, 0.01 * abs(n)) for c in cands for n in nums_in_tools)
            claims.append({"text": sent[:200], "kind": "number", "value": x + pct,
                           "status": "supported" if ok else "unsupported",
                           "reason": "found in tool outputs" if ok else "not in any tool output"})
            bad |= not ok
        if bad:
            dropped += 1
        else:
            kept.append(sent.strip())
    return {
        "checked_at": datetime.now().isoformat(timespec="seconds"),
        "answer_source": "stub_verifier",
        "claims": claims,
        "dropped": dropped,
        "confidence_before": base_confidence,
        "confidence_after": round(max(0.2, base_confidence - 0.1 * dropped), 2),
        "verified_answer": " ".join(kept),
    }


def verify(answer: str, tool_calls: list[dict], cfg: dict, base_confidence: float = 0.8) -> dict:
    try:
        from logpulse.verify.verifier import verify_answer  # laptop B
    except ImportError:
        verify_answer = None
    if verify_answer is not None:
        return verify_answer(answer, tool_calls, cfg, base_confidence=base_confidence)
    res = _stub_verify_answer(answer, tool_calls, cfg, base_confidence)
    with open(cfg["paths"]["verification"], "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    return res
