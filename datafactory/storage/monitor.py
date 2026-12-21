"""Resource + throughput monitoring (CPU, RAM, rates, ETA).

Reads Linux ``/proc`` directly so there is no hard dependency on psutil;
CPU-only friendly and cheap enough to sample every couple of seconds.
"""

from __future__ import annotations

import os
import threading
import time
from typing import Any

from ..util import RateTracker, now_iso


def _read_cpu_times() -> tuple[int, int]:
    """Return (idle, total) jiffies from /proc/stat."""
    with open("/proc/stat", "r", encoding="utf-8") as f:
        parts = f.readline().split()
    values = [int(x) for x in parts[1:]]
    idle = values[3] + (values[4] if len(values) > 4 else 0)  # idle + iowait
    return idle, sum(values)


def _read_meminfo() -> dict[str, int]:
    info: dict[str, int] = {}
    with open("/proc/meminfo", "r", encoding="utf-8") as f:
        for line in f:
            key, _, rest = line.partition(":")
            rest = rest.strip().split()[0] if rest.strip() else "0"
            try:
                info[key] = int(rest) * 1024  # kB -> bytes
            except ValueError:
                continue
    return info


def process_rss_bytes() -> int:
    try:
        with open("/proc/self/statm", "r", encoding="utf-8") as f:
            pages = int(f.read().split()[1])
        return pages * os.sysconf("SC_PAGE_SIZE")
    except (OSError, IndexError, ValueError):
        return 0


class ResourceMonitor:
    """Samples system/process usage in a background thread."""

    def __init__(self, sample_interval: float = 2.0):
        self.sample_interval = sample_interval
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self.cpu_percent = 0.0
        self.mem_used = 0
        self.mem_total = 0
        self.mem_available = 0
        self.process_rss = 0
        self._last_cpu: tuple[int, int] | None = None
        self._last_wall = 0.0

    def _sample(self) -> None:
        try:
            idle, total = _read_cpu_times()
            now = time.monotonic()
            with self._lock:
                if self._last_cpu and total > self._last_cpu[1]:
                    d_total = total - self._last_cpu[1]
                    d_idle = idle - self._last_cpu[0]
                    self.cpu_percent = max(
                        0.0, min(100.0, 100.0 * (1 - d_idle / d_total)))
                self._last_cpu = (idle, total)
                self._last_wall = now
            mem = _read_meminfo()
            with self._lock:
                self.mem_total = mem.get("MemTotal", 0)
                self.mem_available = mem.get("MemAvailable", 0)
                self.mem_used = self.mem_total - self.mem_available
                self.process_rss = process_rss_bytes()
        except OSError:
            pass

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._sample()
            self._stop.wait(self.sample_interval)

    def start(self) -> None:
        if self._thread:
            return
        self._sample()
        self._thread = threading.Thread(target=self._loop, daemon=True,
                                        name="df-monitor")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
            self._thread = None

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "cpu_percent": round(self.cpu_percent, 1),
                "mem_used_bytes": self.mem_used,
                "mem_total_bytes": self.mem_total,
                "mem_available_bytes": self.mem_available,
                "process_rss_bytes": self.process_rss,
            }


class ProgressTracker:
    """Tracks per-stage throughput and produces progress/ETA snapshots."""

    def __init__(self):
        self.started_at = time.monotonic()
        self.bytes_rates: dict[str, RateTracker] = {}
        self.item_rates: dict[str, RateTracker] = {}
        self.totals: dict[str, int] = {}

    def _rate(self, table: dict[str, RateTracker], key: str) -> RateTracker:
        if key not in table:
            table[key] = RateTracker()
        return table[key]

    def add_bytes(self, key: str, n: int) -> None:
        self.totals[key] = self.totals.get(key, 0) + n
        self._rate(self.bytes_rates, key).tick(n)

    def add_items(self, key: str, n: int = 1) -> None:
        key_i = f"items:{key}"
        self.totals[key_i] = self.totals.get(key_i, 0) + n
        self._rate(self.item_rates, key).tick(n)

    def rate(self, key: str, item: bool = False) -> float:
        table = self.item_rates if item else self.bytes_rates
        k = f"items:{key}" if item else key
        return self._rate(table, k).rate

    def eta(self, remaining_bytes: float) -> float | None:
        r = self.rate("verified_bytes") or self.rate("extracted_bytes")
        if r <= 0 or remaining_bytes <= 0:
            return None
        return remaining_bytes / r

    def snapshot(self) -> dict[str, Any]:
        elapsed = max(0.001, time.monotonic() - self.started_at)
        return {
            "elapsed_seconds": round(elapsed, 1),
            "totals": dict(self.totals),
            "rates": {
                "raw_bytes_per_s": round(self.rate("raw_bytes"), 1),
                "extracted_bytes_per_s": round(self.rate("extracted_bytes"), 1),
                "cleaned_bytes_per_s": round(self.rate("cleaned_bytes"), 1),
                "verified_bytes_per_s": round(self.rate("verified_bytes"), 1),
                "pages_per_s": round(self.rate("pages", item=True), 2),
                "records_per_s": round(self.rate("records", item=True), 2),
            },
            "started_at": now_iso(),
        }


def format_duration(seconds: float | None) -> str:
    if seconds is None or seconds != seconds or seconds == float("inf"):
        return "unknown"
    seconds = int(seconds)
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m {seconds % 60}s"
    return f"{seconds // 3600}h {(seconds % 3600) // 60}m"
