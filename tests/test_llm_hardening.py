"""LLM assistance is optional, bounded, validated, and has fallback (§1A.B)."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from datafactory.agent.llm import (LLMResponse, ToolCall, TransientLLMError,
                                   build_llm, chat_with_retry)
from datafactory.config import Config, LLMConfig


class _FlakyClient:
    """Fails twice with a transient error, then answers."""

    name = "flaky"

    def __init__(self, failures: int = 2):
        self.failures = failures
        self.calls = 0

    async def chat(self, messages, tools=None) -> LLMResponse:
        self.calls += 1
        if self.calls <= self.failures:
            raise httpx.ConnectError("connection reset")
        return LLMResponse(content="ok", raw={"usage": {}})

    async def close(self) -> None:
        pass


class _HangingClient:
    name = "hanging"

    async def chat(self, messages, tools=None) -> LLMResponse:
        await asyncio.sleep(60)
        raise AssertionError("must have timed out")

    async def close(self) -> None:
        pass


class _HugeResponseClient:
    name = "huge"

    async def chat(self, messages, tools=None) -> LLMResponse:
        return LLMResponse(content="x", raw={"blob": "y" * 2_000_000})

    async def close(self) -> None:
        pass


def test_llm_disabled_by_default():
    assert build_llm(Config().llm) is None, \
        "basic dataset creation must never require an LLM"


def test_retry_succeeds_after_transient_failures():
    client = _FlakyClient(failures=2)

    async def run():
        return await chat_with_retry(client, [], max_retries=3,
                                     timeout_seconds=5)

    resp = asyncio.run(run())
    assert resp.content == "ok"
    assert client.calls == 3


def test_permanent_errors_are_not_retried():
    class _Forbidden:
        name = "forbidden"

        async def chat(self, messages, tools=None):
            req = httpx.Request("POST", "http://x")
            resp = httpx.Response(401, request=req)
            raise httpx.HTTPStatusError("unauthorized", request=req,
                                        response=resp)

    async def run():
        return await chat_with_retry(_Forbidden(), [], max_retries=3,
                                     timeout_seconds=5)

    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(run())


def test_timeout_cancels_hanging_calls():
    async def run():
        return await chat_with_retry(_HangingClient(), [], max_retries=0,
                                     timeout_seconds=0.2)

    with pytest.raises((TimeoutError, asyncio.TimeoutError)):
        asyncio.run(run())


def test_oversized_responses_are_rejected():
    async def run():
        return await chat_with_retry(_HugeResponseClient(), [], max_retries=0,
                                     timeout_seconds=5, max_response_bytes=1000)

    with pytest.raises(ValueError):
        asyncio.run(run())


def test_llm_config_defaults_are_safe():
    cfg = LLMConfig()
    assert cfg.enabled is False
    assert cfg.max_retries == 2
    assert cfg.timeout_seconds > 0
    assert cfg.max_response_bytes > 0


def test_planner_meta_records_mode_without_llm():
    from datafactory.agent.planner import parse_instruction
    p = parse_instruction("Create a Python dataset", Config())
    assert p.planner_meta["mode"] == "deterministic"
    assert p.planner_meta["llm_assisted"] is False
    assert p.planner_meta["taxonomy_version"]
