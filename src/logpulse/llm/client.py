"""Provider-agnostic LLM client supporting Groq (primary), OpenAI/Anthropic/Gemini, and rule fallback."""

from __future__ import annotations

import json
import os
from typing import Any, Callable, Dict, List

from logpulse.logger import get_logger

log = get_logger("llm")


class LLMClient:
    """Provider-agnostic wrapper with tool-calling loop and deterministic fallback."""

    def __init__(self, provider: str | None = None, model: str | None = None, timeout: float = 20.0):
        self.provider = (provider or os.getenv("LLM_PROVIDER", "groq")).strip().lower()
        self.model = model or os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
        self.timeout = timeout

    def is_available(self) -> bool:
        if self.provider == "none":
            return False
        if self.provider == "groq":
            return bool(os.getenv("GROQ_API_KEY"))
        if self.provider == "openai":
            return bool(os.getenv("OPENAI_API_KEY"))
        if self.provider == "anthropic":
            return bool(os.getenv("ANTHROPIC_API_KEY"))
        if self.provider == "gemini":
            return bool(os.getenv("GEMINI_API_KEY"))
        return False

    def chat_with_tools(
        self,
        system_prompt: str,
        user_prompt: str,
        tools: List[Dict[str, Any]],
        tool_executor: Callable[[str, Dict[str, Any]], Any],
        max_rounds: int = 5,
    ) -> Dict[str, Any]:
        if self.provider == "groq" and os.getenv("GROQ_API_KEY"):
            try:
                return self._run_groq(system_prompt, user_prompt, tools, tool_executor, max_rounds)
            except Exception as exc:
                log.warning(f"Groq call failed ({exc}); returning fallback signal.")
                return {"ok": False, "provider": "fallback", "error": str(exc), "tool_calls": []}

        return {"ok": False, "provider": "fallback", "error": f"provider={self.provider} unavailable", "tool_calls": []}

    def _run_groq(
        self,
        system_prompt: str,
        user_prompt: str,
        tools: List[Dict[str, Any]],
        tool_executor: Callable[[str, Dict[str, Any]], Any],
        max_rounds: int,
    ) -> Dict[str, Any]:
        from groq import Groq

        client = Groq(api_key=os.getenv("GROQ_API_KEY"), timeout=self.timeout)
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        trace: List[Dict[str, Any]] = []

        for _ in range(max_rounds):
            resp = client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=tools if tools else None,
                tool_choice="auto" if tools else None,
                temperature=0.2,
                max_tokens=1024,
            )
            msg = resp.choices[0].message
            tool_calls = getattr(msg, "tool_calls", None) or []

            if not tool_calls:
                return {
                    "ok": True,
                    "provider": "groq",
                    "model": self.model,
                    "content": msg.content or "",
                    "tool_calls": trace,
                }

            messages.append({
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                    }
                    for tc in tool_calls
                ],
            })

            for tc in tool_calls:
                fn_name = tc.function.name
                try:
                    fn_args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    fn_args = {}
                result = tool_executor(fn_name, fn_args)
                serialized = json.dumps(result, default=str)[:6000]
                trace.append({"tool": fn_name, "args": fn_args, "output": result, "output_preview": serialized[:300]})
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "name": fn_name,
                    "content": serialized,
                })

        final = client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.2,
            max_tokens=1024,
        )
        return {
            "ok": True,
            "provider": "groq",
            "model": self.model,
            "content": final.choices[0].message.content or "",
            "tool_calls": trace,
        }
