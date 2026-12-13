from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
import threading
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, TypeVar

T = TypeVar("T")


def hash_key(namespace: str, raw_key: str) -> str:
    """Return a fixed-length SHA-256 cache key so sensitive inputs (e.g. addresses) are never stored raw."""
    digest = hashlib.sha256(f"{namespace}:{raw_key}".encode("utf-8")).hexdigest()
    return f"{namespace}:{digest}"


class CacheStore:
    """Two-tier (in-memory LRU + SQLite WAL) TTL cache with async singleflight deduplication."""

    def __init__(self, db_path: Path, max_memory_items: int = 512) -> None:
        self._db_path = db_path
        self._max_memory_items = max_memory_items
        self._memory: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self._mem_lock = threading.Lock()
        self._db_lock = threading.Lock()
        self._inflight: dict[str, asyncio.Future[Any]] = {}
        self._writes_since_prune = 0

        self._conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA temp_store=MEMORY")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS cache (
                key TEXT PRIMARY KEY,
                expires_at REAL NOT NULL,
                value TEXT NOT NULL
            )
            """
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_cache_expires ON cache(expires_at)"
        )
        self._conn.commit()

    def close(self) -> None:
        with self._db_lock:
            self._conn.close()

    def _mem_get(self, key: str, now: float) -> Any | None:
        with self._mem_lock:
            entry = self._memory.get(key)
            if entry is None:
                return None
            expires_at, value = entry
            if expires_at <= now:
                del self._memory[key]
                return None
            self._memory.move_to_end(key)
            return value

    def _mem_set(self, key: str, expires_at: float, value: Any) -> None:
        with self._mem_lock:
            self._memory[key] = (expires_at, value)
            self._memory.move_to_end(key)
            while len(self._memory) > self._max_memory_items:
                self._memory.popitem(last=False)

    def _db_get(self, key: str, now: float) -> tuple[float, Any] | None:
        with self._db_lock:
            row = self._conn.execute(
                "SELECT expires_at, value FROM cache WHERE key = ?", (key,)
            ).fetchone()
            if row is None:
                return None
            expires_at, raw = row
            if expires_at <= now:
                self._conn.execute("DELETE FROM cache WHERE key = ?", (key,))
                self._conn.commit()
                return None
            return expires_at, json.loads(raw)

    def _db_set(self, key: str, expires_at: float, value: Any, now: float) -> None:
        serialized = json.dumps(value)
        with self._db_lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO cache (key, expires_at, value) VALUES (?, ?, ?)",
                (key, expires_at, serialized),
            )
            self._writes_since_prune += 1
            if self._writes_since_prune >= 50:
                self._conn.execute("DELETE FROM cache WHERE expires_at <= ?", (now,))
                self._writes_since_prune = 0
            self._conn.commit()

    async def get(self, namespace: str, raw_key: str, *, memory_only: bool = False) -> Any | None:
        key = hash_key(namespace, raw_key)
        now = time.time()
        hit = self._mem_get(key, now)
        if hit is not None:
            return hit
        if memory_only:
            return None
        db_hit = await asyncio.to_thread(self._db_get, key, now)
        if db_hit is None:
            return None
        expires_at, value = db_hit
        self._mem_set(key, expires_at, value)
        return value

    async def set(
        self,
        namespace: str,
        raw_key: str,
        value: Any,
        ttl_seconds: int,
        *,
        memory_only: bool = False,
    ) -> None:
        key = hash_key(namespace, raw_key)
        now = time.time()
        expires_at = now + ttl_seconds
        self._mem_set(key, expires_at, value)
        if not memory_only:
            await asyncio.to_thread(self._db_set, key, expires_at, value, now)

    async def get_or_compute(
        self,
        namespace: str,
        raw_key: str,
        ttl_seconds: int,
        factory: Callable[[], Awaitable[T]],
        *,
        memory_only: bool = False,
        should_cache: Callable[[T], bool] | None = None,
    ) -> tuple[T, bool]:
        """Return (value, cached_hit) with singleflight deduplication for concurrent identical keys."""
        cached = await self.get(namespace, raw_key, memory_only=memory_only)
        if cached is not None:
            return cached, True

        key = hash_key(namespace, raw_key)
        existing = self._inflight.get(key)
        if existing is not None:
            return await asyncio.shield(existing), True

        loop = asyncio.get_running_loop()
        future: asyncio.Future[Any] = loop.create_future()
        self._inflight[key] = future
        try:
            result = await factory()
            if should_cache is None or should_cache(result):
                await self.set(namespace, raw_key, result, ttl_seconds, memory_only=memory_only)
            if not future.done():
                future.set_result(result)
            return result, False
        except BaseException as exc:
            if not future.done():
                future.set_exception(exc)
                # Mark exception retrieved in case there are no concurrent waiters.
                future.exception()
            raise
        finally:
            self._inflight.pop(key, None)

    def stats(self) -> dict[str, int]:
        with self._mem_lock:
            mem_count = len(self._memory)
        with self._db_lock:
            db_count = self._conn.execute("SELECT COUNT(*) FROM cache").fetchone()[0]
        return {
            "memory_entries": mem_count,
            "sqlite_entries": db_count,
            "inflight_tasks": len(self._inflight),
        }

