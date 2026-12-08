"""Verifier hook used by the Advisor and the LangGraph "verify" node."""

from __future__ import annotations

from logpulse.verify.verifier import verify_answer


def verify(answer: str, tool_calls: list[dict], cfg: dict, base_confidence: float = 0.8) -> dict:
    """Check every claim in `answer` against the tool outputs and the run; writes verification.json."""
    return verify_answer(answer, tool_calls, cfg, base_confidence=base_confidence)
