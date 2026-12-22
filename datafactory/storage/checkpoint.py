"""Job state, frontier queue and checkpoints (sqlite backed).

Everything needed to pause, crash or kill a job and resume it later lives
here: the durable URL frontier, provider cursors, phase and counters.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from ..util import now_iso


class Phase:
    INIT = "init"
    PLANNING = "planning"
    DISCOVERY = "discovery"
    COLLECTING = "collecting"
    EXPORTING = "exporting"
    DONE = "done"
    FAILED = "failed"
    PAUSED = "paused"


class FrontierStatus:
    PENDING = "pending"
    PROCESSING = "processing"
    DONE = "done"
    FAILED = "failed"
    SKIPPED = "skipped"


class JobState:
    """Persistent job database (also used as the crawl frontier)."""

    def __init__(self, db_path: Path):
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.db_path = Path(db_path)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._lock = threading.RLock()
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS job (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    instruction TEXT, config_json TEXT, phase TEXT,
                    created_at TEXT, updated_at TEXT, error TEXT
                );
                CREATE TABLE IF NOT EXISTS counters (
                    key TEXT PRIMARY KEY, value INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS providers (
                    name TEXT PRIMARY KEY, state_json TEXT,
                    done INTEGER DEFAULT 0, updated_at TEXT
                );
                CREATE TABLE IF NOT EXISTS frontier (
                    url TEXT PRIMARY KEY,
                    provider TEXT, depth INTEGER DEFAULT 0,
                    meta_json TEXT, status TEXT DEFAULT 'pending',
                    attempts INTEGER DEFAULT 0, last_error TEXT,
                    record_id TEXT, updated_at TEXT
                );
                CREATE INDEX IF NOT EXISTS frontier_status ON frontier(status);
                CREATE TABLE IF NOT EXISTS events (
                    ts TEXT, level TEXT, message TEXT
                );
                CREATE TABLE IF NOT EXISTS processed (
                    url TEXT PRIMARY KEY, ts TEXT
                );
                """
            )
            self._conn.commit()

    # --------------------------------------------------------------- job
    def init_job(self, instruction: str, config_json: str) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR IGNORE INTO job(id, instruction, config_json, phase,"
                " created_at, updated_at) VALUES (1,?,?,?,?,?)",
                (instruction, config_json, Phase.INIT, now_iso(), now_iso()))
            self._conn.commit()

    def set_phase(self, phase: str, error: str | None = None) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE job SET phase=?, error=?, updated_at=? WHERE id=1",
                (phase, error, now_iso()))
            self._conn.commit()

    def get_phase(self) -> str:
        with self._lock:
            row = self._conn.execute("SELECT phase FROM job WHERE id=1").fetchone()
        return row[0] if row else Phase.INIT

    def get_job(self) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT instruction, config_json, phase, created_at, updated_at,"
                " error FROM job WHERE id=1").fetchone()
        if not row:
            return None
        keys = ["instruction", "config_json", "phase", "created_at",
                "updated_at", "error"]
        return dict(zip(keys, row))

    # --------------------------------------------------------- counters
    def incr(self, key: str, delta: int = 1) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO counters(key, value) VALUES (?,?)"
                " ON CONFLICT(key) DO UPDATE SET value = value + excluded.value",
                (key, delta))
            self._conn.commit()

    def set_counter(self, key: str, value: int) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO counters(key, value) VALUES (?,?)"
                " ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, value))
            self._conn.commit()

    def get_counter(self, key: str) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM counters WHERE key=?", (key,)).fetchone()
        return int(row[0]) if row else 0

    def counters(self) -> dict[str, int]:
        with self._lock:
            rows = self._conn.execute("SELECT key, value FROM counters").fetchall()
        return {k: int(v) for k, v in rows}

    def add_counters(self, updates: dict[str, int]) -> None:
        if not updates:
            return
        with self._lock:
            for key, delta in updates.items():
                self._conn.execute(
                    "INSERT INTO counters(key, value) VALUES (?,?)"
                    " ON CONFLICT(key) DO UPDATE SET value = value + excluded.value",
                    (key, delta))
            self._conn.commit()

    # -------------------------------------------------------- providers
    def set_provider_state(self, name: str, state: dict[str, Any],
                           done: bool = False) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO providers(name, state_json, done, updated_at)"
                " VALUES (?,?,?,?)"
                " ON CONFLICT(name) DO UPDATE SET state_json=excluded.state_json,"
                " done=excluded.done, updated_at=excluded.updated_at",
                (name, json.dumps(state), int(done), now_iso()))
            self._conn.commit()

    def get_provider_state(self, name: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT state_json, done FROM providers WHERE name=?",
                (name,)).fetchone()
        if not row:
            return None
        state = json.loads(row[0] or "{}")
        state["_done"] = bool(row[1])
        return state

    def provider_done(self, name: str) -> bool:
        st = self.get_provider_state(name)
        return bool(st and st.get("_done"))

    # --------------------------------------------------------- frontier
    def frontier_add(self, items: Iterable[tuple[str, str, int, dict]]) -> int:
        """Insert (url, provider, depth, meta) tuples; ignore duplicates."""
        rows = []
        ts = now_iso()
        for url, provider, depth, meta in items:
            rows.append((url, provider, depth, json.dumps(meta), ts))
        if not rows:
            return 0
        with self._lock:
            cur = self._conn.executemany(
                "INSERT OR IGNORE INTO frontier(url, provider, depth, meta_json,"
                " updated_at) VALUES (?,?,?,?,?)", rows)
            self._conn.commit()
        return cur.rowcount or 0

    def frontier_claim(self) -> dict[str, Any] | None:
        """Atomically claim one pending URL for processing."""
        with self._lock:
            row = self._conn.execute(
                "SELECT url, provider, depth, meta_json, attempts FROM frontier"
                " WHERE status=? ORDER BY rowid LIMIT 1",
                (FrontierStatus.PENDING,)).fetchone()
            if not row:
                return None
            self._conn.execute(
                "UPDATE frontier SET status=?, attempts=attempts+1,"
                " updated_at=? WHERE url=?",
                (FrontierStatus.PROCESSING, now_iso(), row[0]))
            self._conn.commit()
        return {
            "url": row[0], "provider": row[1], "depth": row[2],
            "meta": json.loads(row[3] or "{}"), "attempts": row[4],
        }

    def frontier_complete(self, url: str, record_id: str = "") -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE frontier SET status=?, record_id=?, updated_at=?"
                " WHERE url=?",
                (FrontierStatus.DONE, record_id, now_iso(), url))
            self._conn.commit()

    def frontier_fail(self, url: str, error: str, retry: bool = True) -> None:
        with self._lock:
            if retry:
                self._conn.execute(
                    "UPDATE frontier SET status=?, last_error=?, updated_at=?"
                    " WHERE url=?",
                    (FrontierStatus.PENDING, error[:500], now_iso(), url))
            else:
                self._conn.execute(
                    "UPDATE frontier SET status=?, last_error=?, updated_at=?"
                    " WHERE url=?",
                    (FrontierStatus.FAILED, error[:500], now_iso(), url))
            self._conn.commit()

    def frontier_requeue_processing(self) -> int:
        """On resume: put 'processing' rows back to pending (crash recovery)."""
        with self._lock:
            cur = self._conn.execute(
                "UPDATE frontier SET status=? WHERE status=?",
                (FrontierStatus.PENDING, FrontierStatus.PROCESSING))
            self._conn.commit()
        return cur.rowcount or 0

    def frontier_counts(self) -> dict[str, int]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT status, COUNT(*) FROM frontier GROUP BY status").fetchall()
        return {s: int(c) for s, c in rows}

    def frontier_pending(self) -> int:
        return self.frontier_counts().get(FrontierStatus.PENDING, 0)

    def url_processed(self, url: str) -> bool:
        """True when the orchestrator already turned this URL into records."""
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM processed WHERE url=?", (url,)).fetchone()
        return bool(row)

    def mark_processed(self, url: str) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR IGNORE INTO processed(url, ts) VALUES (?,?)",
                (url, now_iso()))
            self._conn.commit()

    def commit_items(self, processed: list[str],
                     frontier_done: list[str]) -> None:
        """Mark a batch of collected items done, in one transaction.

        Call only after the items' records are durable: a URL marked here is
        never collected again.
        """
        ts = now_iso()
        with self._lock:
            self._conn.executemany(
                "UPDATE frontier SET status=?, updated_at=? WHERE url=?",
                [(FrontierStatus.DONE, ts, url) for url in frontier_done])
            self._conn.executemany(
                "INSERT OR IGNORE INTO processed(url, ts) VALUES (?,?)",
                [(url, ts) for url in processed])
            self._conn.commit()

    def url_seen(self, url: str) -> bool:
        """True when this URL was already collected (status done)."""
        with self._lock:
            row = self._conn.execute(
                "SELECT status FROM frontier WHERE url=?", (url,)).fetchone()
        return bool(row and row[0] == FrontierStatus.DONE)

    def url_mark(self, url: str, provider: str = "", record_id: str = "") -> bool:
        """Mark a URL as collected. Returns False if it was already done
        (used for idempotent resume of API-based collection)."""
        with self._lock:
            row = self._conn.execute(
                "SELECT status FROM frontier WHERE url=?", (url,)).fetchone()
            if row and row[0] == FrontierStatus.DONE:
                return False
            self._conn.execute(
                "INSERT INTO frontier(url, provider, meta_json, status,"
                " record_id, updated_at) VALUES (?,?,?,?,?,?)"
                " ON CONFLICT(url) DO UPDATE SET status=excluded.status,"
                " provider=excluded.provider, record_id=excluded.record_id,"
                " updated_at=excluded.updated_at",
                (url, provider, "{}", FrontierStatus.DONE, record_id, now_iso()))
            self._conn.commit()
        return True

    # ---------------------------------------------------------- events
    def log_event(self, level: str, message: str) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO events(ts, level, message) VALUES (?,?,?)",
                (now_iso(), level, message[:2000]))
            self._conn.commit()

    def recent_events(self, limit: int = 50) -> list[tuple[str, str, str]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT ts, level, message FROM events"
                " ORDER BY rowid DESC LIMIT ?", (limit,)).fetchall()
        return list(reversed(rows))

    def close(self) -> None:
        with self._lock:
            self._conn.close()
