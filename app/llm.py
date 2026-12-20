"""LLM layer: one small interface, two implementations.

* OpenAICompatLLM talks to any OpenAI-compatible endpoint (Gemini, Groq,
  OpenAI, DeepSeek, Ollama...) with native tool calling.
* ScriptedLLM replays canned replies, so the whole agent stack is testable
  offline and deterministically.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]
    # Provider-specific fields that must be echoed back unchanged, e.g. Gemini's
    # thought_signature in extra_content (required for multi-step tool calling).
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class LLMReply:
    content: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)

    def as_message(self) -> dict[str, Any]:
        """The assistant turn in OpenAI chat format, to append to history."""
        msg: dict[str, Any] = {"role": "assistant", "content": self.content or ""}
        if self.tool_calls:
            msg["tool_calls"] = [
                {
                    **tc.extra,
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": json.dumps(tc.arguments, ensure_ascii=False)},
                }
                for tc in self.tool_calls
            ]
        return msg


class LLM(Protocol):
    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> LLMReply: ...


class LLMError(RuntimeError):
    pass


class OpenAICompatLLM:
    def __init__(self, api_key: str, model: str, base_url: str | None = None, temperature: float = 0.2,
                 reasoning_effort: str | None = None, timeout: float = 90):
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key, base_url=base_url, max_retries=5, timeout=timeout)  # backs off on 429 using retry-after
        self.model = model
        self.temperature = temperature
        self.reasoning_effort = reasoning_effort

    def chat(self, messages, tools=None) -> LLMReply:
        kwargs: dict[str, Any] = {"model": self.model, "messages": messages, "temperature": self.temperature}
        if tools:
            kwargs["tools"] = tools
        if self.reasoning_effort:
            kwargs["reasoning_effort"] = self.reasoning_effort
        try:
            resp = self.client.chat.completions.create(**kwargs)
        except Exception as exc:  # network, auth, rate limit
            raise LLMError(f"{type(exc).__name__}: {exc}") from exc
        msg = resp.choices[0].message
        calls = []
        for i, tc in enumerate(msg.tool_calls or []):
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            raw = tc.model_dump(exclude_none=True)
            extra = {k: v for k, v in raw.items() if k not in ("id", "type", "function")}
            calls.append(ToolCall(id=tc.id or f"call_{i}", name=tc.function.name, arguments=args, extra=extra))
        return LLMReply(content=msg.content, tool_calls=calls)


class ScriptedLLM:
    """Replays replies in order. A reply may be a callable taking the messages."""

    def __init__(self, replies: list[LLMReply | Callable[[list[dict]], LLMReply]]):
        self.replies = list(replies)
        self.calls: list[list[dict[str, Any]]] = []

    def chat(self, messages, tools=None) -> LLMReply:
        self.calls.append([dict(m) for m in messages])
        if not self.replies:
            raise LLMError("ScriptedLLM ran out of replies")
        nxt = self.replies.pop(0)
        return nxt(messages) if callable(nxt) else nxt


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def parse_json(text: str | None) -> Any:
    """Parse JSON from a model reply, tolerating code fences and chatter around it."""
    if not text:
        raise ValueError("empty reply")
    m = _FENCE.search(text)
    if m:
        text = m.group(1)
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    for open_c, close_c in (("{", "}"), ("[", "]")):
        start, end = text.find(open_c), text.rfind(close_c)
        if start != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError("no JSON object found in reply")
