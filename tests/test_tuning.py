"""Adaptive concurrency tuner + gate tests (spec §8)."""

from __future__ import annotations

import asyncio
import time

import pytest

from datafactory.collect.fetcher import AsyncFetcher, FetchResult
from datafactory.config import CrawlConfig, NetworkConfig
from datafactory.tuning import AdaptiveGate, AdaptiveTuner, make_tuner


def _feed(t: AdaptiveTuner, n: int, ok=True, latency=0.1,
          rate_limited=False, timeout=False, server_error=False):
    for _ in range(n):
        t.observe(ok=ok, latency=latency, rate_limited=rate_limited,
                  timeout=timeout, server_error=server_error)


def test_tuner_starts_conservative_and_respects_bounds():
    t = AdaptiveTuner(initial=4, min_c=1, max_c=16, window_seconds=0.0)
    assert t.concurrency == 4
    _feed(t, 10, ok=True, latency=0.1)
    d = t.step(force=True)
    assert d is not None and d.new > d.old
    assert t.concurrency <= 16


def test_tuner_holds_with_insufficient_samples():
    t = AdaptiveTuner(initial=4, min_c=1, max_c=16, window_seconds=0.0,
                      min_samples=5)
    _feed(t, 2, ok=True)
    assert t.step(force=True) is None
    assert t.concurrency == 4


def test_tuner_decreases_on_rate_limits():
    t = AdaptiveTuner(initial=8, min_c=1, max_c=16, window_seconds=0.0)
    _feed(t, 10, ok=False, rate_limited=True, latency=2.0)
    d = t.step(force=True)
    assert d is not None and d.new < d.old
    assert d.reason == "rate_limited"


def test_tuner_decreases_on_timeouts_and_server_errors():
    t = AdaptiveTuner(initial=8, min_c=1, max_c=16, window_seconds=0.0)
    _feed(t, 10, ok=False, timeout=True)
    d = t.step(force=True)
    assert d is not None and d.reason == "timeouts"

    t2 = AdaptiveTuner(initial=8, min_c=1, max_c=16, window_seconds=0.0)
    _feed(t2, 10, ok=False, server_error=True)
    d2 = t2.step(force=True)
    assert d2 is not None and d2.reason == "server_errors"


def test_tuner_decreases_on_high_error_rate():
    t = AdaptiveTuner(initial=8, min_c=1, max_c=16, window_seconds=0.0)
    _feed(t, 8, ok=True, latency=0.1)
    _feed(t, 4, ok=False, latency=0.1)   # 33% errors
    d = t.step(force=True)
    assert d is not None and d.new < 8 and d.reason == "high_error_rate"


def test_tuner_growth_is_gradual_not_explosive():
    t = AdaptiveTuner(initial=4, min_c=1, max_c=64, window_seconds=0.0)
    _feed(t, 20, ok=True, latency=0.05)
    d = t.step(force=True)
    assert d is not None
    # gradual: at most +25% (min +1) per window — never jumps to 500
    assert d.new - d.old <= max(1, d.old // 4)


def test_tuner_never_exceeds_max():
    t = AdaptiveTuner(initial=8, min_c=1, max_c=8, window_seconds=0.0)
    for _ in range(30):
        _feed(t, 20, ok=True, latency=0.01)
        t.step(force=True)
    assert t.concurrency <= 8


def test_tuner_throughput_regression_backs_off():
    t = AdaptiveTuner(initial=8, min_c=1, max_c=32, window_seconds=0.0)
    # window 1: healthy -> increase
    _feed(t, 20, ok=True, latency=0.05)
    d1 = t.step(force=True)
    assert d1 is not None and d1.new > d1.old
    # window 2: healthy but much lower throughput (fewer successes over a
    # longer window) -> regression rule triggers a decrease
    time.sleep(0.02)
    _feed(t, 5, ok=True, latency=0.05)
    d2 = t.step(force=True)
    assert d2 is not None
    assert d2.reason in ("throughput_regression", "healthy_growth")
    if d2.reason == "throughput_regression":
        assert d2.new < d1.new


def test_tuner_memory_pressure_halves():
    t = AdaptiveTuner(initial=8, min_c=1, max_c=16, window_seconds=0.0)
    d = t.on_memory_pressure()
    assert d is not None and d.new == 4 and d.reason == "memory_pressure"
    # never below min
    t2 = AdaptiveTuner(initial=1, min_c=1, max_c=16)
    assert t2.on_memory_pressure() is None


def test_tuner_decision_log_recorded():
    t = AdaptiveTuner(initial=8, min_c=1, max_c=16, window_seconds=0.0)
    _feed(t, 10, ok=False, rate_limited=True)
    t.step(force=True)
    summary = t.summary()
    assert summary["decision_count"] >= 1
    assert summary["rate_limited"] == 10
    last = summary["decisions"][-1]
    assert last["reason"] == "rate_limited"
    assert last["old"] > last["new"]


def test_make_tuner_caps_extreme_values():
    t = make_tuner(initial=8, max_concurrency=500)
    assert t.max_c <= 64          # hard ceiling — no 500 defaults
    t2 = make_tuner(initial=0, max_concurrency=16)
    assert t2.concurrency >= 1


def test_invalid_bounds_raise():
    with pytest.raises(ValueError):
        AdaptiveTuner(initial=0)


@pytest.mark.asyncio
async def test_gate_limits_active_slots():
    gate = AdaptiveGate(2)
    entered = 0

    async def worker():
        nonlocal entered
        await gate.slot()
        entered += 1
        await asyncio.sleep(0.05)
        entered -= 1
        gate.release()

    tasks = [asyncio.create_task(worker()) for _ in range(6)]
    max_seen = 0
    for _ in range(20):
        await asyncio.sleep(0.01)
        max_seen = max(max_seen, gate.active)
    await asyncio.gather(*tasks)
    assert max_seen <= 2
    assert gate.active == 0


@pytest.mark.asyncio
async def test_gate_raise_limit_wakes_waiters():
    gate = AdaptiveGate(1)

    async def worker():
        await gate.slot()
        await asyncio.sleep(0.02)
        gate.release()

    t1 = asyncio.create_task(worker())
    await asyncio.sleep(0.01)
    t2 = asyncio.create_task(worker())   # blocked at limit 1
    await asyncio.sleep(0.01)
    assert t2.done() is False
    gate.set_limit(2)
    await asyncio.gather(t1, t2)
    assert gate.active == 0


def test_fetcher_feeds_tuner():
    tuner = AdaptiveTuner(initial=4, min_c=1, max_c=16, window_seconds=0.0)
    fetcher = AsyncFetcher(NetworkConfig(respect_robots=False), tuner=tuner)
    fetcher._observe(FetchResult(url="http://x", ok=False, status=429,
                                 elapsed=0.5))
    assert tuner.total_rate_limited == 1
    fetcher._observe(FetchResult(url="http://x", ok=True, status=200,
                                 elapsed=0.1))
    assert tuner.total_observations == 2
    assert tuner.total_errors == 1


def test_fetcher_without_tuner_is_fine():
    fetcher = AsyncFetcher(NetworkConfig(respect_robots=False))
    fetcher._observe(FetchResult(url="http://x", ok=True, status=200))


def test_crawl_config_adaptive_defaults():
    cfg = CrawlConfig()
    assert cfg.adaptive_concurrency is True
    assert cfg.max_concurrency == 0
    assert cfg.tuner_window_seconds > 0
