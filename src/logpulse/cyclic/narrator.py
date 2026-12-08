"""Narrator (live stream) and Advisor Q&A for the cyclic orchestration, both streamed token by token.

Narrator: turns a batch of router steps into a short running commentary: WHY the Router picked each
agent and WHAT that agent did. It costs tokens, so the web page only calls it while the operator
has live narration switched on; otherwise `plain_narration` (no LLM) is shown.

Advisor Q&A: answers questions about a live or finished run, grounded only in the run's own record
(trace, claims, report). After the stream ends, the plain-code Verifier checks the answer against
that record and the result is sent as the last event.

Both mask PII before anything leaves the machine and fall back to deterministic text without a key.
Stream format: one JSON object per line: {"t":"delta","text":..} ... {"t":"done", ...}.
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Dict, Iterator, List, Optional

from logpulse.cyclic.guardrails import mask_pii
from logpulse.cyclic.llm import _model, llm_available
from logpulse.logger import get_logger

log = get_logger("cyclic.narrator")

NARRATOR = """You are the Narrator agent of a multi-agent incident investigation. You watch the Router
(plain code) hand work to agents (Sentinel, Pathologist, Investigator, Memory, Forecaster, Precursor
Analyst, Skeptic, Commander, Advisor, Reality, Human). For the steps given, write a live commentary:
for each step or run of related steps, one sentence on WHY the Router chose that agent (its reason)
and one on WHAT happened (the action). Keep claim ids (A-.., H-.., F-..), services and numbers exactly
as given; never invent any. Plain sentences, no headings, no lists, at most 90 words."""

ADVISOR = """You are the Advisor agent of a multi-agent incident investigation. Answer the operator's
question using ONLY the run record given (router trace, claims with their checks, report). Cite claim
ids (A-.., H-.., F-..) and log line ids written inline as L123 (no brackets) that appear in the record.
Each claim's "status" is its FINAL status and "last_change" is the transition that produced it (an
"appeal granted" means the appeal turned a rejected claim into a verified one). Each human_decision
says "by": the operator, or the Commander when the operator left the gate to it; say who decided when
it explains an outcome. No markdown, no bold. If the record does not
answer the question, say so. Be concise: at most 150 words, plain sentences."""


def _client():
    """No SDK retries: a rate-limited stream must fail fast so the page can say so instead of hanging."""
    from groq import Groq

    return Groq(api_key=os.getenv("GROQ_API_KEY"), timeout=float(os.getenv("GROQ_TIMEOUT", "30")), max_retries=0)


def _why(exc: Exception) -> str:
    msg = str(exc)
    if "429" in msg or "rate limit" in msg.lower():
        m = re.search(r"try again in ([0-9.]+m?s)", msg)
        return f"Groq rate limit (tokens per minute) reached{f'; retry in {m.group(1)}' if m else ''}"
    return msg[:160]


def _line(obj: Dict[str, Any]) -> str:
    return json.dumps(obj, default=str) + "\n"


def _stream(system: str, user: str, max_tokens: int) -> Iterator[Dict[str, Any]]:
    """Yield {"t":"delta"} events from Groq, then {"t":"usage"}; raises on failure."""
    masked, n_masked = mask_pii(user)
    kwargs: Dict[str, Any] = dict(model=_model(), temperature=0.2, max_tokens=max_tokens, stream=True,
                                  messages=[{"role": "system", "content": system}, {"role": "user", "content": masked}])
    if "gpt-oss" in _model():
        kwargs["extra_body"] = {"reasoning_effort": os.getenv("GROQ_REASONING_EFFORT", "low")}
    t0 = time.time()
    tokens = 0
    for chunk in _client().chat.completions.create(**kwargs):  # noqa: SIM
        if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
            yield {"t": "delta", "text": chunk.choices[0].delta.content}
        xg = getattr(chunk, "x_groq", None)
        usage = getattr(xg, "usage", None) if xg is not None else None
        if usage is not None:
            tokens = int(getattr(usage, "total_tokens", 0) or 0)
    log.info(f"stream ok ({time.time() - t0:.1f}s, {tokens} tok, {n_masked} masked)")
    yield {"t": "usage", "tokens": tokens, "masked": n_masked}


# ---------------------------------------------------------------- narration
def _compact_step(s: Dict[str, Any]) -> Dict[str, Any]:
    return {"step": s.get("step"), "agent": s.get("agent"), "why": str(s.get("reason", ""))[:200],
            "what": str(s.get("action", ""))[:320]}


def plain_narration(steps: List[Dict[str, Any]]) -> str:
    """Free, deterministic commentary (used when live narration is off or no key is set)."""
    out = []
    for s in steps:
        out.append(f"#{s.get('step')} {str(s.get('agent', '')).capitalize()} because {s.get('reason', '')}: {str(s.get('action', ''))[:200]}")
    return "\n".join(out)


def narrate(steps: List[Dict[str, Any]]) -> Iterator[str]:
    steps = [_compact_step(s) for s in steps][-12:]
    if not steps:
        yield _line({"t": "done", "tokens": 0, "source": "none"})
        return
    if not llm_available():
        yield _line({"t": "delta", "text": plain_narration(steps)})
        yield _line({"t": "done", "tokens": 0, "source": "deterministic"})
        return
    try:
        tokens = 0
        for ev in _stream(NARRATOR, json.dumps(steps), max_tokens=700):
            if ev["t"] == "usage":
                tokens = ev["tokens"]
            else:
                yield _line(ev)
        yield _line({"t": "done", "tokens": tokens, "source": "llm"})
    except Exception as exc:  # fall back, never break the page
        yield _line({"t": "delta", "text": f"[{_why(exc)}: plain-code narration]\n" + plain_narration(steps)})
        yield _line({"t": "done", "tokens": 0, "source": "deterministic", "error": _why(exc)})


# ---------------------------------------------------------------- Advisor Q&A
def run_record(case: Optional[Dict[str, Any]], steps: List[Dict[str, Any]], pending: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """The facts the Advisor may use: a finished case file, or the live steps (+ approval payload)."""
    if case:
        claims = [{"id": c["id"], "kind": c["kind"], "status": c["status"], "scope": c["scope"], "statement": c["statement"][:240],
                   "confidence": c["confidence"], "evidence": c["evidence_line_ids"][:6],
                   "failed_checks": [k["name"] + ": " + k["detail"][:120] for k in c.get("checks", []) if not k["ok"]],
                   "last_change": (c.get("history") or [{}])[-1].get("note", "")[:200]}
                  for c in case.get("claims", {}).values()]
        rep = case.get("report", {})
        hyps = [{"id": c["id"], "service": c["scope"], "status": c["status"], "confidence": c["confidence"],
                 "history": [f"r{h.get('round')} {h.get('event')} by {h.get('by')}: {str(h.get('note', ''))[:140]}" for h in c.get("history", [])][-10:]}
                for c in case.get("claims", {}).values() if c["kind"] == "hypothesis"]
        # most decisive facts first: the record is cut to fit the prompt, so the tail is what gets lost
        return {
            "status": "finished", "visible_until": case.get("visible_until"),
            "human_decisions": case.get("human_decisions", []), "operator_rejected_services": case.get("rejected_services", []),
            "root_cause": rep.get("root_cause"), "overall_confidence": rep.get("overall_confidence"),
            "root_cause_hypotheses": hyps,
            "appeals": [{"claim": a["claim_id"], "status": a["status"], "argument": a["argument"][:140], "decision": a["decision_note"][:140]}
                        for a in case.get("appeals", [])],
            "recommendations": [{"title": r["title"], "target": r["target"], "cites": r.get("cited_line_ids")}
                                for r in rep.get("recommendations", [])],
            "advisor_brief": case.get("advice", {}).get("sections", []),
            "executive_summary": rep.get("executive_summary", "")[:1200],
            "precursors": [{"event": p["event_id"], "lift": p["lift"], "lead_min": p["median_lead_minutes"]} for p in case.get("precursors", [])],
            "claims": [c for c in claims if c["kind"] != "hypothesis"][:30],
            "trace": [_compact_step(t) for t in case.get("trace", [])][-25:],
            "evidence_records": rep.get("evidence", [])[:8],
        }
    return {"status": "running", "pending_approval": pending, "trace": [_compact_step(s) for s in steps][-40:]}


def _fallback_answer(question: str, record: Dict[str, Any], llm_off: bool = True) -> str:
    words = {w for w in re.findall(r"[a-z0-9_.:-]{3,}", question.lower())}
    hits = []
    for t in record.get("trace", []):
        text = f"{t['why']} {t['what']}".lower()
        if words & set(re.findall(r"[a-z0-9_.:-]{3,}", text)):
            hits.append(f"#{t['step']} {t['agent']}: {t['what'][:180]}")
    if record.get("root_cause"):
        hits.insert(0, f"Root cause: {record['root_cause'].get('service')} (confidence {record.get('overall_confidence')}).")
    if not hits and record.get("trace"):  # nothing matched: show the latest steps
        hits = [f"#{t['step']} {t['agent']}: {t['what'][:180]}" for t in record["trace"][-4:]]
    return "\n".join(hits[:6]) or ("Nothing in the run record matches this question" + (" (LLM is off)." if llm_off else "."))


def ask(question: str, record: Dict[str, Any], history: Optional[List[Dict[str, str]]] = None) -> Iterator[str]:
    question = question.strip()[:500]
    if not llm_available():
        ans = _fallback_answer(question, record)
        yield _line({"t": "delta", "text": ans})
        yield _line({"t": "done", "tokens": 0, "source": "deterministic"})
        return
    convo = "".join(f"\nPrevious Q: {h.get('q', '')[:200]}\nPrevious A: {h.get('a', '')[:400]}" for h in (history or [])[-3:])
    user = f"RUN RECORD:\n{json.dumps(record, default=str)[:9000]}\n{convo}\nQUESTION: {question}"
    text, tokens = "", 0
    try:
        for ev in _stream(ADVISOR, user, max_tokens=900):
            if ev["t"] == "usage":
                tokens = ev["tokens"]
            else:
                text += ev["text"]
                yield _line(ev)
    except Exception as exc:
        ans = _fallback_answer(question, record, llm_off=False)
        yield _line({"t": "delta", "text": f"[{_why(exc)}. Keyword matches from the run record instead:]\n{ans}"})
        yield _line({"t": "done", "tokens": 0, "source": "deterministic", "error": _why(exc)})
        return
    # guardrail: check every claim id / line id the answer cites against the record
    blob = json.dumps(record, default=str)
    ids = set(re.findall(r"\b[AHF]-[0-9a-f]{6}\b", text))
    lines = set(re.findall(r"\bL(\d+)\b", text))
    unknown_ids = sorted(i for i in ids if i not in blob)
    known_lines = set(re.findall(r"\bL(\d+)\b", blob))
    for arr in re.findall(r'\[([\d,\s]+)\]', blob):  # every list of integers in the record is a list of line ids
        known_lines |= set(re.findall(r"\d+", arr))
    unknown_lines = sorted(f"L{x}" for x in lines if x not in known_lines)
    ok = not unknown_ids and not unknown_lines
    yield _line({"t": "done", "tokens": tokens, "source": "llm", "verified": ok,
                 "unsupported": unknown_ids + unknown_lines, "cited": sorted(ids) + sorted(f"L{x}" for x in lines)})
