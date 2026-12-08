"""Guardrails, one function per row of the guardrail table.

| Agent        | Guardrail                 | Function                    |
|--------------|---------------------------|-----------------------------|
| Sentinel     | Schema validation         | schema_validation           |
| Sentinel     | Data integrity check      | integrity_snapshot / verify_integrity |
| Sentinel     | PII masking               | mask_pii                    |
| Pathologist  | Evidence threshold        | evidence_threshold          |
| Pathologist  | Detector agreement check  | detector_agreement          |
| Investigator | Evidence requirement      | evidence_requirement        |
| Memory Agent | Historical verification   | historical_verification     |
| Skeptic      | Contradiction check       | (agents/skeptic.py)         |
| Router       | Decision policy           | CaseFile.set_status         |
| Findings     | Report validation         | (agents/commander.py, plain-code Verifier) |

All are plain code. They log a GuardrailEvent on the case file either way.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

from logpulse import state as S
from logpulse.cyclic.casefile import CaseFile, Claim
from logpulse.cyclic.context import RunContext, file_sha256

KNOWN_LEVELS = {"TRACE", "DEBUG", "INFO", "NOTICE", "WARN", "WARNING", *S.SEVERE_LEVELS, "UNKNOWN", ""}

# ---------------------------------------------------------------- Sentinel: schema validation
def schema_validation(case: CaseFile, ctx: RunContext) -> Dict[str, int]:
    df = ctx.all_parsed
    bad_ts = int(df[S.COL_TIMESTAMP].isna().sum())
    bad_content = int((df[S.COL_CONTENT].astype(str).str.strip() == "").sum())
    bad_level = int((~df[S.COL_LEVEL].astype(str).str.upper().isin(KNOWN_LEVELS)).sum())
    dup_ids = int(df[S.COL_LINE_ID].duplicated().sum())
    bad_event = int((df[S.COL_EVENT_ID] < 0).sum())
    rejected = bad_ts + bad_content + bad_level + dup_ids + bad_event
    adapter_rejected = int(case.ingest.get("lines_bad", 0))
    total = max(1, len(df) + adapter_rejected)
    share = (rejected + adapter_rejected) / total
    res = {"rows": int(len(df)), "adapter_rejected": adapter_rejected, "null_timestamp": bad_ts,
           "empty_content": bad_content, "unknown_level": bad_level, "duplicate_line_id": dup_ids,
           "bad_event_id": bad_event, "rejected_share": round(share, 4)}
    case.guard("sentinel", "schema_validation", share < 0.05,
               f"{rejected + adapter_rejected} of {total} records rejected ({share:.2%}); {res}")
    return res


# ---------------------------------------------------------------- Sentinel: data integrity
def integrity_snapshot(case: CaseFile) -> None:
    case.integrity = {"raw_sha256": file_sha256(case.raw_path), "raw_path": case.raw_path}
    case.guard("sentinel", "data_integrity", True, f"raw log fingerprint {case.integrity['raw_sha256'][:16]}")


def verify_integrity(case: CaseFile, ctx: RunContext, cited: List[int]) -> bool:
    """Raw file unchanged since ingest and every cited record still matches the original text."""
    now = file_sha256(case.raw_path)
    same = now == case.integrity.get("raw_sha256")
    raw = _raw_text(case.raw_path)
    rows = ctx.lines(sorted(set(cited))[:60])
    missing = [int(r[S.COL_LINE_ID]) for _, r in rows.iterrows() if str(r[S.COL_CONTENT])[:120] not in raw]
    ok = same and not missing
    case.guard("sentinel", "data_integrity", ok,
               f"raw fingerprint {'unchanged' if same else 'CHANGED'}; {len(rows) - len(missing)}/{len(rows)} "
               f"cited records match the original log" + (f"; mismatched L{missing[:5]}" if missing else ""))
    case.integrity.update({"verified_at_report": ok, "cited_checked": int(len(rows)), "cited_mismatched": missing})
    return ok


_RAW_CACHE: Dict[str, str] = {}


def _raw_text(path: str) -> str:
    if path not in _RAW_CACHE:
        p = Path(path)
        files = sorted(x for x in p.rglob("*") if x.is_file()) if p.is_dir() else [p]
        _RAW_CACHE[path] = "\n".join(f.read_text(encoding="utf-8", errors="replace") for f in files)
    return _RAW_CACHE[path]


# ---------------------------------------------------------------- Sentinel: PII masking
_PII = [
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "<EMAIL>"),
    (re.compile(r"(?i)\b(password|passwd|pwd|secret|token|api[_-]?key|authorization)\b(\s*[:=]\s*|\s+)\S+"), r"\1=<REDACTED>"),
    (re.compile(r"\bgsk_[A-Za-z0-9]{20,}\b"), "<API_KEY>"),
    (re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"), "<IP>"),
    (re.compile(r"(?<![\w-])[0-9a-f]{32}(?![\w-])"), "<ACCOUNT_ID>"),  # OpenStack user / project ids
    (re.compile(r"\b(?:\d[ -]?){13,16}\b"), "<CARD>"),
]


def mask_pii(text: str) -> Tuple[str, int]:
    n = 0
    for rx, rep in _PII:
        text, k = rx.subn(rep, text)
        n += k
    return text, n


# ---------------------------------------------------------------- Pathologist
def evidence_threshold(case: CaseFile, claim: Claim, ctx: RunContext, min_lines: int = 2, min_score: float = 0.3) -> bool:
    n_ok = len(ctx.existing_ids(claim.evidence_line_ids))
    score = float(claim.data.get("score", claim.confidence))
    ok = n_ok >= min_lines and score >= min_score
    return case.guard("pathologist", "evidence_threshold", ok,
                      f"{n_ok} visible evidence lines (needs {min_lines}), score {score:.2f} (needs {min_score})", claim.id)


def detector_agreement(case: CaseFile, claim: Claim, extreme: float) -> bool:
    sigs = claim.data.get("signals", [])
    kinds = sorted({s["signal"] for s in sigs})
    strongest = max((s["strength"] for s in sigs), default=0.0)
    ok = len(kinds) >= 2 or strongest >= extreme
    return case.guard("pathologist", "detector_agreement", ok,
                      f"{len(kinds)} independent detector(s) {kinds}, strongest {strongest:.2f} (alone confirms at {extreme})", claim.id)


# ---------------------------------------------------------------- Investigator
def evidence_requirement(case: CaseFile, claim: Claim, ctx: RunContext, agent: str = "investigator") -> bool:
    ids = [int(i) for i in claim.evidence_line_ids]
    ok_ids = ctx.existing_ids(ids)
    bad = [i for i in ids if i not in ok_ids]
    ok = bool(ids) and not bad
    return case.guard(agent, "evidence_requirement", ok,
                      f"{len(ok_ids)}/{len(ids)} cited records exist in the visible log" + (f"; unknown L{bad[:5]}" if bad else ""),
                      claim.id)


# ---------------------------------------------------------------- Memory Agent
def historical_verification(case: CaseFile, match: dict, ctx: RunContext, min_jaccard: float = 0.35) -> bool:
    comps = set(ctx.parsed[S.COL_COMPONENT].astype(str))
    svc_present = match.get("root_cause") in comps
    ok = match.get("jaccard", 0.0) >= min_jaccard and svc_present
    return case.guard("memory", "historical_verification", ok,
                      f"past case {match.get('run_id')} similarity {match.get('jaccard', 0):.2f} (needs {min_jaccard}); "
                      f"its root cause {match.get('root_cause')} {'is' if svc_present else 'is NOT'} a component of this log")


def timestamp_in_visible(ctx: RunContext, ts: str) -> bool:
    try:
        t = pd.Timestamp(ts)
    except ValueError:
        return False
    df = ctx.parsed
    return df[S.COL_TIMESTAMP].min() <= t <= df[S.COL_TIMESTAMP].max() + pd.Timedelta(minutes=ctx.minutes)
