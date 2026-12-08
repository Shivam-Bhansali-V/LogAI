"""Groq LLM access for the cyclic agents: JSON calls, PII masking, self-correction.

`self_correcting_text` is the closed loop from the brief: the agent drafts,
evaluates its own draft with the plain-code Verifier, sends the exact
unsupported claims back as critique, and redrafts. After max attempts it keeps
only the sentences the Verifier could back up. Everything falls back to
deterministic text when no key is set or the call fails.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Callable, Dict, List, Optional

from logpulse.cyclic.casefile import CaseFile
from logpulse.cyclic.guardrails import mask_pii
from logpulse.logger import get_logger
from logpulse.verify.verifier import verify_answer

log = get_logger("cyclic.llm")

_DISABLED = {"value": False}


def disable_llm(flag: bool = True) -> None:
    _DISABLED["value"] = flag


def llm_available() -> bool:
    return (not _DISABLED["value"]) and bool(os.getenv("GROQ_API_KEY")) and os.getenv("LLM_PROVIDER", "groq") == "groq"


def _client():
    from groq import Groq

    return Groq(api_key=os.getenv("GROQ_API_KEY"), timeout=float(os.getenv("GROQ_TIMEOUT", "30")))


def _model() -> str:
    return os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")


def _mask(case: CaseFile, agent: str, text: str) -> str:
    masked, n = mask_pii(text)
    if n:
        case.guard("sentinel", "pii_masking", True, f"{n} sensitive token(s) masked before {agent} LLM call")
    return masked


def chat(case: CaseFile, agent: str, system: str, user: str, json_mode: bool = False,
         max_tokens: int = 900, temperature: float = 0.2) -> Optional[str]:
    if not llm_available():
        return None
    user = _mask(case, agent, user)
    for attempt in range(3):
        try:
            t0 = time.time()
            kwargs: Dict[str, Any] = dict(model=_model(), temperature=temperature, max_tokens=max_tokens,
                                          messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
            if json_mode:
                kwargs["response_format"] = {"type": "json_object"}
            if "gpt-oss" in _model():
                kwargs["extra_body"] = {"reasoning_effort": os.getenv("GROQ_REASONING_EFFORT", "low")}
            resp = _client().chat.completions.create(**kwargs)
            case.llm_calls += 1
            out = resp.choices[0].message.content or ""
            log.info(f"{agent} LLM call ok ({time.time() - t0:.1f}s, {getattr(resp.usage, 'total_tokens', '?')} tok)")
            return out
        except Exception as exc:  # rate limits, timeouts, json_validate_failed
            msg = str(exc)
            case.llm_errors.append(f"{agent}: {msg[:200]}")
            if "rate" in msg.lower() or "429" in msg:
                time.sleep(2 + 3 * attempt)
                continue
            if json_mode and attempt == 0:
                continue
            break
    return None


def chat_json(case: CaseFile, agent: str, system: str, user: str, max_tokens: int = 900) -> Optional[dict]:
    out = chat(case, agent, system + "\nRespond with a single JSON object only.", user, json_mode=True, max_tokens=max_tokens)
    if not out:
        return None
    try:
        return json.loads(out)
    except json.JSONDecodeError:
        s, e = out.find("{"), out.rfind("}")
        try:
            return json.loads(out[s:e + 1]) if s >= 0 else None
        except json.JSONDecodeError:
            return None


def self_correcting_text(
    case: CaseFile,
    agent: str,
    cfg: dict,
    system: str,
    task: str,
    facts: Dict[str, Any],
    fallback: Callable[[], str],
    max_tokens: int = 900,
) -> Dict[str, Any]:
    """Draft -> Verifier -> critique -> redraft. Returns text plus the loop's record."""
    tool_calls = [{"tool": "case_facts", "args": {}, "output": facts}]
    attempts: List[Dict[str, Any]] = []
    critique = ""
    best: Optional[Dict[str, Any]] = None
    max_iters = 1 + case.budget.max_self_corrections

    if llm_available():
        facts_txt = json.dumps(facts, default=str)[:12000]
        for i in range(max_iters):
            user = f"{task}\n\nFACTS (the only source you may use):\n{facts_txt}"
            if critique:
                user += f"\n\nYOUR PREVIOUS DRAFT:\n{attempts[-1]['draft']}\n\nVERIFIER CRITIQUE (fix every item, drop what you cannot support):\n{critique}"
            draft = chat(case, agent, system, user, max_tokens=max_tokens)
            if not draft:
                break
            res = verify_answer(draft, tool_calls, cfg)
            bad = [c for c in res["claims"] if c["status"] == "unsupported"]
            attempts.append({"iteration": i + 1, "draft": draft, "unsupported": len(bad),
                             "claims": len(res["claims"]), "confidence": res["confidence_after"]})
            if best is None or len(bad) < best["unsupported"]:
                best = {"text": draft, "verified": res["verified_answer"], "unsupported": len(bad), "confidence": res["confidence_after"]}
            if not bad:
                break
            critique = "\n".join(f"- {c['kind']} '{c['value']}' in \"{c['text'][:140]}\": {c['reason']}" for c in bad[:12])

    if best is None:
        text = fallback()
        res = verify_answer(text, tool_calls, cfg)
        best = {"text": text, "verified": res["verified_answer"], "unsupported": res["dropped"], "confidence": res["confidence_after"]}
        source = "deterministic"
    else:
        source = "llm"

    final = best["text"] if best["unsupported"] == 0 else (best["verified"] or best["text"])
    record = {"agent": agent, "round": case.round, "source": source, "iterations": len(attempts),
              "unsupported_per_iteration": [a["unsupported"] for a in attempts],
              "final_unsupported": best["unsupported"], "corrected": len(attempts) > 1}
    case.self_corrections.append(record)
    return {"text": final, "source": source, "confidence": best["confidence"], "loop": record}
