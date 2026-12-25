"""AI NLU provider adapters: one interface, many backends (mission: AI-first NLU).

Every backend implements :class:`NLUProvider`:

* ``openai_compat`` — any OpenAI-compatible /chat/completions API (OpenAI,
  Azure, vLLM, LM Studio, llama.cpp server, Together, Groq, OpenRouter,
  DeepSeek, ...) — the standard for *API-based* models;
* ``ollama`` — a local Ollama server (``/api/chat``) — the standard for
  *compatible local models*;
* ``anthropic`` — the Anthropic Messages API (API-based).

All backends are async, bounded (timeout, retries with backoff, response
size caps), configurable (base_url / model / api_key_env), and *honest*:
:func:`probe_provider` reports exactly why a provider is unusable instead of
pretending.  No backend imports SDKs — only ``httpx`` — so the execution
engine and this module stay independent from any vendor package.

Nothing here is model-specific configuration baked in: provider + model are
user configuration.  When no provider is configured/reachable the caller
falls back to the deterministic planner and *records that fact* — the system
never claims AI planning happened when it did not.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import random
from dataclasses import dataclass, field
from typing import Any

import httpx

log = logging.getLogger("datafactory.nlu.providers")

# hard response cap: a model response beyond this is refused outright
MAX_RESPONSE_BYTES = 2_000_000


class ProviderError(Exception):
    """Permanent provider problem (auth, bad request) — do not retry."""


class ProviderTransientError(Exception):
    """Retryable transport/server problem (timeout, 5xx, connection)."""


@dataclass
class ProviderResult:
    """One completed provider call (honest, machine-checkable)."""

    ok: bool
    text: str = ""
    provider: str = ""
    model: str = ""
    latency_ms: float = 0.0
    attempts: int = 1
    error: str = ""
    error_kind: str = ""          # permanent | transient | schema | empty
    raw_bytes: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok, "provider": self.provider, "model": self.model,
            "latency_ms": round(self.latency_ms, 1),
            "attempts": self.attempts, "error": self.error[:300],
            "error_kind": self.error_kind, "raw_bytes": self.raw_bytes,
            "metadata": self.metadata,
        }


@dataclass
class NLUConfig:
    """Configuration for the AI NLU planner (provider and model are user
    configuration — nothing is hard-coded to a vendor)."""

    enabled: bool = False
    provider: str = "openai_compat"       # openai_compat | ollama | anthropic
    model: str = ""                       # e.g. "gpt-4o-mini", "qwen2.5:14b"
    base_url: str = ""                    # provider default when empty
    api_key_env: str = "DATAFACTORY_API_KEY"
    timeout_seconds: float = 45.0
    max_retries: int = 2
    max_tokens: int = 1200
    temperature: float = 0.1
    min_confidence: float = 0.5           # below this -> fallback (disclosed)
    cache: bool = True
    prompt_version: str = "2026.12"

    @classmethod
    def from_ai(cls, ai: Any) -> NLUConfig:
        """Build an NLUConfig from the ``ai`` section of user config."""
        return cls(
            enabled=bool(getattr(ai, "enabled", False)),
            provider=getattr(ai, "provider", "openai_compat") or "openai_compat",
            model=getattr(ai, "model", "") or "",
            base_url=getattr(ai, "base_url", "") or "",
            api_key_env=getattr(ai, "api_key_env", "DATAFACTORY_API_KEY"),
            timeout_seconds=float(getattr(ai, "timeout_seconds", 45.0)),
            max_retries=int(getattr(ai, "max_retries", 2)),
            max_tokens=int(getattr(ai, "max_tokens", 1200)),
            temperature=float(getattr(ai, "temperature", 0.1)),
            min_confidence=float(getattr(ai, "min_confidence", 0.5)),
            cache=bool(getattr(ai, "cache", True)),
            prompt_version=getattr(ai, "prompt_version", "2026.12"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled, "provider": self.provider,
            "model": self.model, "base_url": self.base_url or "(default)",
            "api_key_env": self.api_key_env,
            "timeout_seconds": self.timeout_seconds,
            "max_retries": self.max_retries, "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "min_confidence": self.min_confidence, "cache": self.cache,
            "prompt_version": self.prompt_version,
        }


class NLUProvider:
    """Interface every backend implements."""

    name = "base"

    def __init__(self, cfg: NLUConfig):
        self.cfg = cfg
        self.model = cfg.model

    async def complete_json(self, system: str, user: str) -> ProviderResult:
        raise NotImplementedError

    async def close(self) -> None:
        pass


def _retry_loop(attempts: int, timeout: float):
    """Async iterator yielding attempt numbers with backoff sleeps."""
    return attempts, timeout


class OpenAICompatProvider(NLUProvider):
    """Any OpenAI-compatible /chat/completions endpoint (JSON mode when the
    server supports it; graceful without)."""

    name = "openai_compat"
    default_base = "https://api.openai.com/v1"

    def __init__(self, cfg: NLUConfig, transport: httpx.AsyncBaseTransport
                 | None = None):
        super().__init__(cfg)
        if not cfg.model:
            raise ProviderError(
                "ai.model is not configured; set ai.provider/ai.model "
                "(e.g. provider: openai_compat, model: gpt-4o-mini)")
        headers = {"Content-Type": "application/json"}
        api_key = os.environ.get(cfg.api_key_env, "")
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        self.client = httpx.AsyncClient(
            timeout=cfg.timeout_seconds, headers=headers,
            transport=transport)

    async def complete_json(self, system: str, user: str) -> ProviderResult:
        payload: dict[str, Any] = {
            "model": self.cfg.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": self.cfg.temperature,
            "max_tokens": self.cfg.max_tokens,
            # JSON mode: honored by OpenAI/vLLM/lmstudio; unknown keys are
            # rejected by some servers, so retry without it on 400
            "response_format": {"type": "json_object"},
        }
        return await self._call(payload, drop_response_format_on_400=True)

    async def _call(self, payload: dict[str, Any],
                    drop_response_format_on_400: bool = False,
                    ) -> ProviderResult:
        import time
        attempts = max(1, self.cfg.max_retries + 1)
        last = ""
        for attempt in range(1, attempts + 1):
            t0 = time.perf_counter()
            try:
                resp = await self.client.post(f"{self._base()}/chat/"
                                              "completions", json=payload)
                latency = (time.perf_counter() - t0) * 1000
                if resp.status_code == 400 and drop_response_format_on_400 \
                        and "response_format" in payload:
                    # server does not support JSON mode: retry once without
                    payload = {k: v for k, v in payload.items()
                               if k != "response_format"}
                    last = "400 with response_format; retrying without it"
                    continue
                if resp.status_code in (401, 403):
                    return ProviderResult(
                        ok=False, provider=self.name, model=self.cfg.model,
                        latency_ms=latency, attempts=attempt,
                        error=f"auth failed ({resp.status_code}); check "
                              f"{self.cfg.api_key_env}",
                        error_kind="permanent")
                if resp.status_code == 400:
                    return ProviderResult(
                        ok=False, provider=self.name, model=self.cfg.model,
                        latency_ms=latency, attempts=attempt,
                        error=f"bad request: {resp.text[:300]}",
                        error_kind="permanent")
                if resp.status_code >= 500 or resp.status_code == 429:
                    last = f"HTTP {resp.status_code}"
                    if attempt < attempts:
                        await asyncio.sleep(_backoff(attempt))
                    continue
                body = resp.content or b""
                if len(body) > MAX_RESPONSE_BYTES:
                    return ProviderResult(
                        ok=False, provider=self.name, model=self.cfg.model,
                        latency_ms=latency, attempts=attempt,
                        error=f"response too large ({len(body)} bytes)",
                        error_kind="schema")
                data = json.loads(body)
                choice = (data.get("choices") or [{}])[0]
                msg = choice.get("message") or {}
                text = msg.get("content") or ""
                usage = data.get("usage") or {}
                return ProviderResult(
                    ok=bool(text.strip()), text=text, provider=self.name,
                    model=data.get("model") or self.cfg.model,
                    latency_ms=latency, attempts=attempt,
                    error_kind="" if text.strip() else "empty",
                    error="" if text.strip() else "empty completion",
                    raw_bytes=len(body),
                    metadata={"usage": usage, "finish_reason":
                              choice.get("finish_reason")})
            except (httpx.TimeoutException, httpx.TransportError,
                    json.JSONDecodeError) as exc:
                latency = (time.perf_counter() - t0) * 1000
                last = f"{type(exc).__name__}: {exc}"
                if attempt < attempts:
                    await asyncio.sleep(_backoff(attempt))
        return ProviderResult(ok=False, provider=self.name,
                              model=self.cfg.model, attempts=attempts,
                              error=last, error_kind="transient")

    def _base(self) -> str:
        return (self.cfg.base_url or self.default_base).rstrip("/")

    async def close(self) -> None:
        await self.client.aclose()


class OllamaProvider(NLUProvider):
    """Local Ollama server (/api/chat, format=json for structured output)."""

    name = "ollama"
    default_base = "http://127.0.0.1:11434"

    def __init__(self, cfg: NLUConfig, transport: httpx.AsyncBaseTransport
                 | None = None):
        super().__init__(cfg)
        if not cfg.model:
            raise ProviderError(
                "ai.model is not configured; set it to an installed Ollama "
                "model (e.g. qwen2.5:14b)")
        self.client = httpx.AsyncClient(
            timeout=max(cfg.timeout_seconds, 120.0),
            transport=transport)

    async def complete_json(self, system: str, user: str) -> ProviderResult:
        import time
        attempts = max(1, self.cfg.max_retries + 1)
        last = ""
        payload: dict[str, Any] = {
            "model": self.cfg.model,
            "stream": False,
            "format": "json",
            "options": {"temperature": self.cfg.temperature,
                        "num_predict": self.cfg.max_tokens},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        for attempt in range(1, attempts + 1):
            t0 = time.perf_counter()
            try:
                resp = await self.client.post(
                    f"{(self.cfg.base_url or self.default_base).rstrip('/')}"
                    "/api/chat", json=payload)
                latency = (time.perf_counter() - t0) * 1000
                if resp.status_code == 404:
                    return ProviderResult(
                        ok=False, provider=self.name, model=self.cfg.model,
                        latency_ms=latency, attempts=attempt,
                        error="model not found on the Ollama server "
                              f"({self.cfg.model}); `ollama pull` it first",
                        error_kind="permanent")
                if resp.status_code >= 500:
                    last = f"HTTP {resp.status_code}"
                    if attempt < attempts:
                        await asyncio.sleep(_backoff(attempt))
                    continue
                body = resp.content or b""
                if len(body) > MAX_RESPONSE_BYTES:
                    return ProviderResult(
                        ok=False, provider=self.name, model=self.cfg.model,
                        latency_ms=latency, attempts=attempt,
                        error=f"response too large ({len(body)} bytes)",
                        error_kind="schema")
                data = json.loads(body)
                if data.get("error"):
                    return ProviderResult(
                        ok=False, provider=self.name, model=self.cfg.model,
                        latency_ms=latency, attempts=attempt,
                        error=str(data["error"])[:300],
                        error_kind="permanent")
                text = ((data.get("message") or {}).get("content")) or ""
                meta = {}
                for k in ("eval_count", "prompt_eval_count",
                          "eval_duration", "model"):
                    if k in data:
                        meta[k] = data[k]
                return ProviderResult(
                    ok=bool(text.strip()), text=text, provider=self.name,
                    model=data.get("model") or self.cfg.model,
                    latency_ms=latency, attempts=attempt,
                    error_kind="" if text.strip() else "empty",
                    error="" if text.strip() else "empty completion",
                    raw_bytes=len(body), metadata=meta)
            except (httpx.TimeoutException, httpx.TransportError,
                    json.JSONDecodeError) as exc:
                latency = (time.perf_counter() - t0) * 1000
                last = f"{type(exc).__name__}: {exc}"
                if attempt < attempts:
                    await asyncio.sleep(_backoff(attempt))
        return ProviderResult(ok=False, provider=self.name,
                              model=self.cfg.model, attempts=attempts,
                              error=last, error_kind="transient")

    async def close(self) -> None:
        await self.client.aclose()


class AnthropicProvider(NLUProvider):
    """Anthropic Messages API (API-based models)."""

    name = "anthropic"
    default_base = "https://api.anthropic.com"

    def __init__(self, cfg: NLUConfig, transport: httpx.AsyncBaseTransport
                 | None = None):
        super().__init__(cfg)
        if not cfg.model:
            raise ProviderError(
                "ai.model is not configured; set an Anthropic model name")
        api_key = os.environ.get(cfg.api_key_env, "")
        if not api_key:
            raise ProviderError(
                f"no API key: set {cfg.api_key_env} for the anthropic "
                "provider")
        self.client = httpx.AsyncClient(
            timeout=cfg.timeout_seconds,
            headers={"x-api-key": api_key,
                     "anthropic-version": "2023-06-01",
                     "Content-Type": "application/json"},
            transport=transport)

    async def complete_json(self, system: str, user: str) -> ProviderResult:
        import time
        t0 = time.perf_counter()
        payload = {
            "model": self.cfg.model,
            "max_tokens": self.cfg.max_tokens,
            "temperature": self.cfg.temperature,
            "system": system,
            "messages": [{"role": "user", "content": user}],
        }
        try:
            resp = await self.client.post(
                f"{(self.cfg.base_url or self.default_base).rstrip('/')}"
                "/v1/messages", json=payload)
            latency = (time.perf_counter() - t0) * 1000
            if resp.status_code in (401, 403, 400):
                return ProviderResult(
                    ok=False, provider=self.name, model=self.cfg.model,
                    latency_ms=latency,
                    error=f"HTTP {resp.status_code}: {resp.text[:200]}",
                    error_kind="permanent")
            body = resp.content or b""
            if len(body) > MAX_RESPONSE_BYTES:
                return ProviderResult(
                    ok=False, provider=self.name, model=self.cfg.model,
                    latency_ms=latency,
                    error=f"response too large ({len(body)} bytes)",
                    error_kind="schema")
            data = json.loads(body)
            blocks = data.get("content") or []
            text = "".join(b.get("text", "") for b in blocks
                           if isinstance(b, dict))
            usage = {k: data.get(k) for k in ("input_tokens", "output_tokens")
                     if data.get(k) is not None}
            return ProviderResult(
                ok=bool(text.strip()), text=text, provider=self.name,
                model=data.get("model") or self.cfg.model,
                latency_ms=latency,
                error_kind="" if text.strip() else "empty",
                error="" if text.strip() else "empty completion",
                raw_bytes=len(body), metadata={"usage": usage})
        except (httpx.TimeoutException, httpx.TransportError,
                json.JSONDecodeError) as exc:
            return ProviderResult(
                ok=False, provider=self.name, model=self.cfg.model,
                latency_ms=(time.perf_counter() - t0) * 1000,
                error=f"{type(exc).__name__}: {exc}", error_kind="transient")

    async def close(self) -> None:
        await self.client.aclose()


def _backoff(attempt: int) -> float:
    """Exponential backoff with jitter, bounded."""
    return min(20.0, (2 ** (attempt - 1)) * 0.5 + random.uniform(0, 0.4))


_PROVIDERS = {"openai_compat": OpenAICompatProvider,
              "ollama": OllamaProvider,
              "anthropic": AnthropicProvider}


def build_nlu_provider(cfg: NLUConfig,
                       transport: httpx.AsyncBaseTransport | None = None,
                       ) -> NLUProvider:
    """Build the configured provider; raises ProviderError with the honest
    reason when the configuration cannot produce a usable backend."""
    cls = _PROVIDERS.get(cfg.provider)
    if cls is None:
        raise ProviderError(
            f"unknown ai.provider {cfg.provider!r}; choose from "
            f"{sorted(_PROVIDERS)}")
    return cls(cfg, transport=transport)


async def probe_provider(cfg: NLUConfig,
                         transport: httpx.AsyncBaseTransport | None = None,
                         ) -> dict[str, Any]:
    """Probe the configured provider *honestly*.

    Returns ``{"available": bool, "reason": str, "provider": ...,
    "model": ...}``.  A real completion round-trip with a tiny prompt is the
    only trustworthy check — configuration alone proves nothing.
    """
    out: dict[str, Any] = {"provider": cfg.provider, "model": cfg.model,
                           "available": False, "reason": ""}
    if not cfg.enabled:
        out["reason"] = ("ai NLU is not enabled (ai.enabled: false); the "
                         "deterministic planner is the active planner")
        return out
    try:
        provider = build_nlu_provider(cfg, transport=transport)
    except ProviderError as exc:
        out["reason"] = str(exc)
        return out
    try:
        result = await provider.complete_json(
            'Reply with exactly {"ok": true} as JSON.', "probe")
        out.update(result.to_dict())
        if result.ok:
            out["available"] = True
            out["reason"] = "probe completion succeeded"
        elif not out.get("reason"):
            out["reason"] = result.error or "probe returned empty content"
        return out
    finally:
        await provider.close()
