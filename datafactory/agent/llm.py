"""LLM backends (kept strictly separate from the engines).

Supports any OpenAI-compatible chat-completions endpoint (OpenAI, vLLM,
llama.cpp server, LM Studio, Together, ...) and Ollama's local API.
If no model is configured the system runs fully on the deterministic
planner — the crawlers/cleaners never depend on an LLM.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from typing import Any

import httpx

from ..config import LLMConfig

log = logging.getLogger("datafactory.llm")


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class LLMResponse:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict)


class LLMClient:
    """Interface every backend implements."""

    name = "base"

    async def chat(self, messages: list[dict[str, Any]],
                   tools: list[dict[str, Any]] | None = None) -> LLMResponse:
        raise NotImplementedError

    async def close(self) -> None:
        pass


class OpenAICompatClient(LLMClient):
    """OpenAI-compatible /chat/completions with function calling."""

    name = "openai_compat"

    def __init__(self, cfg: LLMConfig):
        self.cfg = cfg
        self.base_url = (cfg.base_url or "https://api.openai.com/v1").rstrip("/")
        self.api_key = os.environ.get(cfg.api_key_env, "")
        self.client = httpx.AsyncClient(timeout=120)

    async def chat(self, messages, tools=None) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.cfg.model,
            "messages": messages,
            "temperature": self.cfg.temperature,
            "max_tokens": self.cfg.max_tokens,
        }
        if tools and self.cfg.use_tool_calling:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        resp = await self.client.post(
            f"{self.base_url}/chat/completions",
            json=payload, headers=headers)
        resp.raise_for_status()
        data = resp.json()
        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message", {}) or {}
        calls: list[ToolCall] = []
        for tc in message.get("tool_calls") or []:
            fn = tc.get("function", {})
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            calls.append(ToolCall(id=tc.get("id", ""), name=fn.get("name", ""),
                                  arguments=args))
        return LLMResponse(content=message.get("content") or "",
                           tool_calls=calls, raw=data)

    async def close(self) -> None:
        await self.client.aclose()


class OllamaClient(LLMClient):
    """Ollama local server (/api/chat) with tool calling."""

    name = "ollama"

    def __init__(self, cfg: LLMConfig):
        self.cfg = cfg
        self.base_url = (cfg.base_url or "http://localhost:11434").rstrip("/")
        self.client = httpx.AsyncClient(timeout=300)

    async def chat(self, messages, tools=None) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.cfg.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": self.cfg.temperature,
                        "num_predict": self.cfg.max_tokens},
        }
        if tools:
            payload["tools"] = tools
        resp = await self.client.post(f"{self.base_url}/api/chat",
                                      json=payload)
        resp.raise_for_status()
        data = resp.json()
        message = data.get("message", {}) or {}
        calls: list[ToolCall] = []
        for tc in message.get("tool_calls") or []:
            fn = tc.get("function", {}) or {}
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            calls.append(ToolCall(id="", name=fn.get("name", ""),
                                  arguments=args))
        return LLMResponse(content=message.get("content") or "",
                           tool_calls=calls, raw=data)

    async def close(self) -> None:
        await self.client.aclose()


def build_llm(cfg: LLMConfig) -> LLMClient | None:
    """Return a configured LLM client or None (deterministic mode)."""
    if not cfg.enabled:
        return None
    try:
        if cfg.provider == "openai_compat":
            if not cfg.model:
                log.warning("LLM enabled but no model configured")
                return None
            return OpenAICompatClient(cfg)
        if cfg.provider == "ollama":
            return OllamaClient(cfg)
        if cfg.provider in ("none", ""):
            return None
        log.warning("unknown LLM provider %r", cfg.provider)
    except Exception as exc:  # noqa: BLE001
        log.warning("LLM init failed (%s); falling back to deterministic mode",
                    exc)
    return None


# ----------------------------------------------------------- v0.6 hardening
class TransientLLMError(Exception):
    """A retryable transport-level failure (timeouts, 5xx, connection)."""


async def chat_with_retry(client: LLMClient, messages: list[dict[str, Any]],
                          tools: list[dict[str, Any]] | None = None, *,
                          timeout_seconds: float = 60.0,
                          max_retries: int = 2,
                          max_response_bytes: int = 1_000_000
                          ) -> LLMResponse:
    """Call ``client.chat`` with timeout, bounded retries and size caps.

    Retries only transient transport errors with exponential backoff +
    jitter; HTTP 4xx (bad request/auth) fail immediately.  Oversized or
    malformed responses raise :class:`TransientLLMError`-free ValueError so
    callers fall back to the deterministic planner.
    """
    import asyncio
    import random as _random

    last_error: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            resp = await asyncio.wait_for(
                client.chat(messages, tools=tools), timeout=timeout_seconds)
            raw_len = len(json.dumps(resp.raw, default=str))
            if raw_len > max_response_bytes:
                raise ValueError(
                    f"LLM response exceeds the {max_response_bytes} byte "
                    "limit; refusing to trust it")
            # schema-level sanity: tool arguments must be dicts of bounded size
            for tc in resp.tool_calls:
                blob = json.dumps(tc.arguments, default=str)
                if len(blob) > max_response_bytes // 2:
                    raise ValueError("tool arguments exceed the size limit")
            return resp
        except (asyncio.TimeoutError, httpx.TransportError,
                httpx.HTTPStatusError) as exc:
            status = getattr(exc, "response", None)
            if status is not None and status.status_code < 500:
                raise          # permanent: auth/bad request — do not retry
            last_error = exc
            if attempt < max_retries:
                delay = min(30.0, (2 ** attempt) * 0.5 + _random.random())
                log.warning("LLM call failed (%s: %s); retry %d/%d in %.1fs",
                            type(exc).__name__, exc, attempt + 1,
                            max_retries, delay)
                await asyncio.sleep(delay)
    raise last_error if last_error else RuntimeError("LLM call failed")
