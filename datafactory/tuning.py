"""Adaptive concurrency tuning for network-bound stages (spec §8).

Design goals from the spec:

* start conservatively and *measure* throughput — never assume a
  configured worker count equals active workers;
* increase gradually while latency and errors stay healthy;
* decrease on rate limits, timeouts, server errors, memory pressure, or
  a measured throughput regression after an increase;
* log every automatic tuning decision (kept for the performance report).

``AdaptiveTuner`` is pure logic (easy to unit-test); ``AdaptiveGate``
applies the tuner's limit to in-flight async work.  Nothing here ever
sets an extreme fixed number such as 500.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any

log = logging.getLogger("datafactory.tuning")

_MAX_DECISIONS = 200


@dataclass
class Decision:
    at: float                 # monotonic timestamp
    old: int
    new: int
    reason: str
    metrics: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"at": round(self.at, 3), "old": self.old, "new": self.new,
                "reason": self.reason,
                "metrics": {k: round(v, 4) for k, v in self.metrics.items()}}


class AdaptiveTuner:
    """AIMD-style concurrency controller driven by observed outcomes."""

    def __init__(self, initial: int, min_c: int = 1, max_c: int = 32,
                 window_seconds: float = 5.0, latency_target: float = 2.0,
                 min_samples: int = 4):
        if initial < 1 or max_c < 1 or min_c < 1:
            raise ValueError("concurrency bounds must be >= 1")
        self.concurrency = max(min_c, min(max_c, initial))
        self.min_c = min_c
        self.max_c = max(max_c, self.concurrency)
        self.window_seconds = window_seconds
        self.latency_target = latency_target
        self.min_samples = min_samples
        self.decisions: list[Decision] = []
        self._window_start = time.monotonic()
        self._reset_window()
        self._prev_throughput: float | None = None
        self._last_change: str = ""        # "up" | "down" | ""
        self.total_observations = 0
        self.total_rate_limited = 0
        self.total_timeouts = 0
        self.total_errors = 0

    # ------------------------------------------------------------- input
    def _reset_window(self) -> None:
        self._ok = 0
        self._fail = 0
        self._rl = 0
        self._timeout = 0
        self._server_err = 0
        self._lat: list[float] = []

    def observe(self, ok: bool, latency: float = 0.0,
                rate_limited: bool = False, timeout: bool = False,
                server_error: bool = False) -> None:
        """Record one completed network operation."""
        self.total_observations += 1
        if rate_limited:
            self.total_rate_limited += 1
        if timeout:
            self.total_timeouts += 1
        if not ok:
            self.total_errors += 1
        if rate_limited:
            self._rl += 1
        if timeout:
            self._timeout += 1
        if server_error:
            self._server_err += 1
        if ok:
            self._ok += 1
        else:
            self._fail += 1
        if latency > 0:
            self._lat.append(latency)

    def on_memory_pressure(self) -> Decision | None:
        """Called by the resource monitor when RSS crosses the budget."""
        new = max(self.min_c, self.concurrency // 2)
        if new == self.concurrency:
            return None
        return self._change(new, "memory_pressure")

    # ------------------------------------------------------------ output
    @property
    def window_ready(self) -> bool:
        return (time.monotonic() - self._window_start) >= self.window_seconds

    @property
    def samples(self) -> int:
        return self._ok + self._fail

    def step(self, force: bool = False) -> Decision | None:
        """Evaluate the current window and adjust the limit.

        Returns the Decision when the limit changed, else None.  ``force``
        evaluates even before the window elapses (used by tests and by
        the final drain).
        """
        if not force and not self.window_ready:
            return None
        elapsed = max(1e-6, time.monotonic() - self._window_start)
        n = self.samples
        if n < self.min_samples:
            # not enough evidence: hold steady (conservative, spec §8)
            self._roll_window(elapsed, throughput=None)
            return None
        err_rate = self._fail / n
        rl_rate = self._rl / n
        timeout_rate = self._timeout / n
        srv_rate = self._server_err / n
        avg_lat = (sum(self._lat) / len(self._lat)) if self._lat else 0.0
        throughput = self._ok / elapsed
        metrics = {"err_rate": err_rate, "rl_rate": rl_rate,
                   "timeout_rate": timeout_rate, "server_err_rate": srv_rate,
                   "avg_latency": avg_lat, "throughput": throughput,
                   "samples": float(n)}

        # --- decrease rules (rate limits / errors / latency first) ------
        if rl_rate >= 0.10:
            decision = self._halve("rate_limited", metrics)
        elif timeout_rate >= 0.20:
            decision = self._halve("timeouts", metrics)
        elif srv_rate >= 0.20:
            decision = self._halve("server_errors", metrics)
        elif err_rate >= 0.30:
            decision = self._halve("high_error_rate", metrics)
        elif avg_lat > self.latency_target * 2.5 and n >= self.min_samples:
            decision = self._halve("high_latency", metrics)
        # --- throughput regression after a previous increase ------------
        elif (self._last_change == "up" and self._prev_throughput is not None
              and throughput < self._prev_throughput * 0.75):
            decision = self._halve("throughput_regression", metrics)
        # --- healthy growth --------------------------------------------
        elif (err_rate < 0.05 and rl_rate == 0 and timeout_rate < 0.05
              and (avg_lat <= self.latency_target or avg_lat == 0.0)
              and self.concurrency < self.max_c):
            step_up = max(1, self.concurrency // 4)
            decision = self._change(
                min(self.max_c, self.concurrency + step_up),
                "healthy_growth", metrics)
        else:
            decision = None          # hold
        self._roll_window(elapsed, throughput=throughput)
        return decision

    # ----------------------------------------------------------- helpers
    def _halve(self, reason: str,
               metrics: dict[str, float] | None = None) -> Decision | None:
        new = max(self.min_c, self.concurrency // 2)
        if new >= self.concurrency:
            new = max(self.min_c, self.concurrency - 1)
        if new == self.concurrency:
            return None
        return self._change(new, reason, metrics)

    def _change(self, new: int, reason: str,
                metrics: dict[str, float] | None = None) -> Decision:
        new = max(self.min_c, min(self.max_c, int(new)))
        old = self.concurrency
        self.concurrency = new
        self._last_change = "up" if new > old else "down"
        d = Decision(at=time.monotonic(), old=old, new=new, reason=reason,
                     metrics=metrics or {})
        self.decisions.append(d)
        if len(self.decisions) > _MAX_DECISIONS:
            del self.decisions[:-_MAX_DECISIONS]
        log.info("tuner: concurrency %d -> %d (%s)", old, new, reason)
        return d

    def _roll_window(self, elapsed: float, throughput: float | None) -> None:
        if throughput is not None:
            self._prev_throughput = throughput
        self._reset_window()
        self._window_start = time.monotonic()

    def summary(self) -> dict[str, Any]:
        return {
            "concurrency": self.concurrency,
            "min": self.min_c,
            "max": self.max_c,
            "observations": self.total_observations,
            "rate_limited": self.total_rate_limited,
            "timeouts": self.total_timeouts,
            "errors": self.total_errors,
            "decisions": [d.to_dict() for d in self.decisions[-20:]],
            "decision_count": len(self.decisions),
        }


class AdaptiveGate:
    """Applies a dynamic concurrency limit to async workers.

    Workers ``await gate.slot()`` before each unit of work; the tuner
    updates the limit via ``set_limit()`` at runtime.  When the limit is
    reached, extra workers wait — active work can never exceed the
    tuner's current value.
    """

    def __init__(self, limit: int):
        if limit < 1:
            raise ValueError("gate limit must be >= 1")
        self._limit = limit
        self._active = 0
        self._cond: asyncio.Condition | None = None

    @property
    def limit(self) -> int:
        return self._limit

    @property
    def active(self) -> int:
        return self._active

    def _condition(self) -> asyncio.Condition:
        # Condition binds to the running loop lazily (py3.10+ safe).
        if self._cond is None:
            self._cond = asyncio.Condition()
        return self._cond

    def set_limit(self, limit: int) -> None:
        self._limit = max(1, int(limit))
        # Wake waiters so a raised limit takes effect immediately.
        if self._cond is not None:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                return
            loop.call_soon(self._notify_all)

    def _notify_all(self) -> None:
        cond = self._cond
        if cond is None:
            return
        # notify_all must hold the lock; schedule safely.
        async def _notify() -> None:
            async with cond:
                cond.notify_all()
        try:
            asyncio.ensure_future(_notify())
        except RuntimeError:  # pragma: no cover - loop closing
            pass

    async def slot(self) -> None:
        """Block until an in-flight slot is free, then take one."""
        cond = self._condition()
        async with cond:
            while self._active >= self._limit:
                await cond.wait()
            self._active += 1

    def release(self) -> None:
        self._active = max(0, self._active - 1)
        cond = self._cond
        if cond is not None:
            try:
                asyncio.ensure_future(self._notify_locked())
            except RuntimeError:  # pragma: no cover
                pass

    async def _notify_locked(self) -> None:
        cond = self._cond
        if cond is None:
            return
        async with cond:
            cond.notify_all()


def make_tuner(initial: int, max_concurrency: int,
               window_seconds: float = 5.0,
               latency_target: float = 2.0) -> AdaptiveTuner:
    """Factory respecting spec §8: conservative start, sane hard cap."""
    initial = max(1, initial)
    max_c = max(initial, min(int(max_concurrency), 64))   # hard ceiling 64
    return AdaptiveTuner(initial=initial, min_c=1, max_c=max_c,
                         window_seconds=window_seconds,
                         latency_target=latency_target)
