"""Provider-adapter tests: REAL HTTP request/response semantics.

Every test drives the actual adapter code through ``httpx.MockTransport``,
which runs the full ``httpx.AsyncClient`` stack (request building, headers,
status handling, JSON parsing) against an in-process HTTP server mock.  This
is not a stub of the adapter: the adapter issues a real HTTP request object
and consumes a real HTTP response object.
"""

from __future__ import annotations

import json

import httpx
import pytest

from datafactory.agent.nlu.providers import (
    AnthropicProvider,
    NLUConfig,
    OllamaProvider,
    OpenAICompatProvider,
    ProviderError,
    build_nlu_provider,
    probe_provider,
)

SYS = "system prompt"
USR = "user prompt"


def _json_response(payload: dict, status: int = 200) -> httpx.Response:
    return httpx.Response(status, json=payload,
                          headers={"content-type": "application/json"})


# --------------------------------------------------------------------------
# OpenAI-compatible adapter
# --------------------------------------------------------------------------

async def test_openai_compat_happy_path_json_mode():
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization", "")
        seen["payload"] = json.loads(request.content)
        return _json_response({
            "model": "gpt-mock",
            "choices": [{"message": {"content": "{\"ok\": true}"},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        })

    cfg = NLUConfig(enabled=True, provider="openai_compat", model="gpt-mock")
    provider = OpenAICompatProvider(cfg, transport=httpx.MockTransport(handler))
    try:
        result = await provider.complete_json(SYS, USR)
    finally:
        await provider.close()

    assert result.ok and result.text == '{"ok": true}'
    assert result.provider == "openai_compat"
    assert result.model == "gpt-mock"
    assert result.metadata["usage"]["completion_tokens"] == 5
    assert result.metadata["finish_reason"] == "stop"
    assert seen["url"].endswith("/v1/chat/completions")
    payload = seen["payload"]
    assert payload["model"] == "gpt-mock"
    assert payload["response_format"] == {"type": "json_object"}
    assert payload["messages"][0] == {"role": "system", "content": SYS}
    assert payload["messages"][1] == {"role": "user", "content": USR}


async def test_openai_compat_sends_bearer_when_key_env_set(monkeypatch):
    monkeypatch.setenv("DATAFACTORY_API_KEY", "sk-test-123")
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["auth"] = request.headers.get("authorization", "")
        return _json_response({"choices": [{"message": {"content": "{}"}}]})

    cfg = NLUConfig(enabled=True, provider="openai_compat", model="m")
    provider = OpenAICompatProvider(cfg, transport=httpx.MockTransport(handler))
    try:
        await provider.complete_json(SYS, USR)
    finally:
        await provider.close()
    assert seen["auth"] == "Bearer sk-test-123"


async def test_openai_compat_retries_400_without_response_format():
    """Servers that reject unknown fields get a graceful no-JSON-mode retry."""
    payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        payloads.append(payload)
        if "response_format" in payload:
            return httpx.Response(400, json={"error": "response_format "
                                                     "unsupported"})
        return _json_response({"choices": [{"message": {"content":
                                                        "{\"ok\": 1}"}}]})

    cfg = NLUConfig(enabled=True, provider="openai_compat", model="m")
    provider = OpenAICompatProvider(cfg, transport=httpx.MockTransport(handler))
    try:
        result = await provider.complete_json(SYS, USR)
    finally:
        await provider.close()
    assert result.ok and result.attempts >= 2
    assert len(payloads) == 2
    assert "response_format" not in payloads[1]


async def test_openai_compat_auth_failure_is_permanent_no_retry():
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(401, json={"error": "bad key"})

    cfg = NLUConfig(enabled=True, provider="openai_compat", model="m",
                    max_retries=3)
    provider = OpenAICompatProvider(cfg, transport=httpx.MockTransport(handler))
    try:
        result = await provider.complete_json(SYS, USR)
    finally:
        await provider.close()
    assert not result.ok
    assert result.error_kind == "permanent"
    assert "DATAFACTORY_API_KEY" in result.error
    assert len(calls) == 1            # auth failures must not be retried


async def test_openai_compat_transient_500_then_success(monkeypatch):
    monkeypatch.setattr("datafactory.agent.nlu.providers._backoff",
                        lambda attempt: 0.0)
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        if len(calls) < 3:
            return httpx.Response(503, text="overloaded")
        return _json_response({"choices": [{"message": {"content":
                                                        "{\"done\": true}"}}]})

    cfg = NLUConfig(enabled=True, provider="openai_compat", model="m",
                    max_retries=2)
    provider = OpenAICompatProvider(cfg, transport=httpx.MockTransport(handler))
    try:
        result = await provider.complete_json(SYS, USR)
    finally:
        await provider.close()
    assert result.ok
    assert result.attempts == 3
    assert len(calls) == 3


async def test_openai_compat_timeout_reports_transient(monkeypatch):
    async def fake_sleep(seconds: float) -> None:
        return None

    monkeypatch.setattr("datafactory.agent.nlu.providers.asyncio.sleep",
                        fake_sleep)
    monkeypatch.setattr("datafactory.agent.nlu.providers._backoff",
                        lambda attempt: 0.0)

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("connection timed out")

    cfg = NLUConfig(enabled=True, provider="openai_compat", model="m",
                    max_retries=1)
    provider = OpenAICompatProvider(cfg, transport=httpx.MockTransport(handler))
    try:
        result = await provider.complete_json(SYS, USR)
    finally:
        await provider.close()
    assert not result.ok
    assert result.error_kind == "transient"
    assert "ConnectTimeout" in result.error
    assert result.attempts == 2       # 1 + retries


async def test_openai_compat_malformed_json_is_transient_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"this is not JSON {{{")

    cfg = NLUConfig(enabled=True, provider="openai_compat", model="m",
                    max_retries=0)
    provider = OpenAICompatProvider(cfg, transport=httpx.MockTransport(handler))
    try:
        result = await provider.complete_json(SYS, USR)
    finally:
        await provider.close()
    assert not result.ok
    assert result.error_kind == "transient"


async def test_openai_compat_oversized_response_rejected():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"x" * (3 * 1024 * 1024))

    cfg = NLUConfig(enabled=True, provider="openai_compat", model="m",
                    max_retries=0)
    provider = OpenAICompatProvider(cfg, transport=httpx.MockTransport(handler))
    try:
        result = await provider.complete_json(SYS, USR)
    finally:
        await provider.close()
    assert not result.ok and result.error_kind == "schema"
    assert "too large" in result.error


async def test_openai_compat_requires_model():
    with pytest.raises(ProviderError, match="ai.model is not configured"):
        OpenAICompatProvider(NLUConfig(enabled=True, provider="openai_compat",
                                       model=""))


# --------------------------------------------------------------------------
# Ollama adapter (local models)
# --------------------------------------------------------------------------

async def test_ollama_happy_path_eval_metadata():
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert str(request.url).endswith("/api/chat")
        assert payload["format"] == "json"
        assert payload["stream"] is False
        assert payload["options"]["temperature"] == cfg.temperature
        return _json_response({
            "model": "qwen2.5:14b",
            "message": {"role": "assistant", "content": "{\"topic\": \"x\"}"},
            "eval_count": 128, "prompt_eval_count": 64,
            "eval_duration": 1000000,
        })

    cfg = NLUConfig(enabled=True, provider="ollama", model="qwen2.5:14b")
    provider = OllamaProvider(cfg, transport=httpx.MockTransport(handler))
    try:
        result = await provider.complete_json(SYS, USR)
    finally:
        await provider.close()
    assert result.ok and result.model == "qwen2.5:14b"
    assert result.metadata["eval_count"] == 128


async def test_ollama_missing_model_hint():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": "model not found"})

    cfg = NLUConfig(enabled=True, provider="ollama", model="nope:7b")
    provider = OllamaProvider(cfg, transport=httpx.MockTransport(handler))
    try:
        result = await provider.complete_json(SYS, USR)
    finally:
        await provider.close()
    assert not result.ok and result.error_kind == "permanent"
    assert "ollama pull" in result.error


async def test_ollama_server_error_field_is_permanent():
    def handler(request: httpx.Request) -> httpx.Response:
        return _json_response({"error": "model requires more memory"})

    cfg = NLUConfig(enabled=True, provider="ollama", model="m",
                    max_retries=0)
    provider = OllamaProvider(cfg, transport=httpx.MockTransport(handler))
    try:
        result = await provider.complete_json(SYS, USR)
    finally:
        await provider.close()
    assert not result.ok and result.error_kind == "permanent"
    assert "more memory" in result.error


# --------------------------------------------------------------------------
# Anthropic adapter
# --------------------------------------------------------------------------

async def test_anthropic_happy_path_headers_and_blocks(monkeypatch):
    monkeypatch.setenv("DATAFACTORY_API_KEY", "ak-test")
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["x-api-key"] = request.headers.get("x-api-key", "")
        seen["version"] = request.headers.get("anthropic-version", "")
        seen["payload"] = json.loads(request.content)
        return _json_response({
            "model": "claude-mock",
            "content": [{"type": "text", "text": "{\"a\": 1}"},
                        {"type": "text", "text": ""}],
            "input_tokens": 12, "output_tokens": 7,
        })

    cfg = NLUConfig(enabled=True, provider="anthropic", model="claude-mock")
    provider = AnthropicProvider(cfg, transport=httpx.MockTransport(handler))
    try:
        result = await provider.complete_json(SYS, USR)
    finally:
        await provider.close()
    assert result.ok and result.text == '{"a": 1}'
    assert seen["x-api-key"] == "ak-test"
    assert seen["version"] == "2023-06-01"
    assert seen["payload"]["system"] == SYS
    assert result.metadata["usage"]["output_tokens"] == 7


async def test_anthropic_requires_api_key(monkeypatch):
    monkeypatch.delenv("DATAFACTORY_API_KEY", raising=False)
    with pytest.raises(ProviderError, match="DATAFACTORY_API_KEY"):
        AnthropicProvider(NLUConfig(enabled=True, provider="anthropic",
                                    model="m"))


# --------------------------------------------------------------------------
# factory + honest probe
# --------------------------------------------------------------------------

def test_build_nlu_provider_unknown_provider():
    with pytest.raises(ProviderError, match="unknown ai.provider"):
        build_nlu_provider(NLUConfig(enabled=True, provider="skynet",
                                     model="m"))


async def test_probe_provider_real_roundtrip_success():
    def handler(request: httpx.Request) -> httpx.Response:
        return _json_response({"choices": [{"message": {"content":
                                                        "{\"ok\": true}"}}]})

    cfg = NLUConfig(enabled=True, provider="openai_compat", model="probe-m")
    probe = await probe_provider(cfg, transport=httpx.MockTransport(handler))
    assert probe["available"] is True
    assert probe["reason"] == "probe completion succeeded"
    assert probe["model"] == "probe-m"


async def test_probe_provider_failure_is_reported_not_available():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": "nope"})

    cfg = NLUConfig(enabled=True, provider="openai_compat", model="probe-m")
    probe = await probe_provider(cfg, transport=httpx.MockTransport(handler))
    assert probe["available"] is False
    assert "auth failed" in probe["reason"]


async def test_probe_provider_disabled_is_honest():
    cfg = NLUConfig(enabled=False, provider="openai_compat", model="m")
    probe = await probe_provider(cfg)
    assert probe["available"] is False
    assert "not enabled" in probe["reason"]


async def test_probe_provider_missing_model_is_honest(monkeypatch):
    monkeypatch.delenv("DATAFACTORY_API_KEY", raising=False)
    cfg = NLUConfig(enabled=True, provider="openai_compat", model="")
    probe = await probe_provider(cfg)
    assert probe["available"] is False
    assert "ai.model" in probe["reason"]
