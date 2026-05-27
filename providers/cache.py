"""
providers/cache.py — SQLite-backed prompt cache for LLM responses.

PURPOSE
───────
Prevents re-running identical API calls during debugging and incremental
reruns. The cache is ONLY used when CACHE_RESPONSES=true in .env.

IMPORTANT SCIENTIFIC NOTE
──────────────────────────
Do NOT use caching for real experiments when temperature > 0.
Caching at temperature=0.2 defeats the purpose of RUNS_PER_CONDITION > 1,
which is to capture output variance.

Use caching ONLY for:
  - Debugging the evaluation pipeline (temperature=0 smoke tests)
  - Replaying failed runs without API cost
  - Development iterations

Cache invalidation
──────────────────
The cache key includes the model name, temperature, and full prompt text.
Changing any of these produces a different key and bypasses the cache.

Usage
─────
    cache = PromptCache("cache/prompts.db")
    key = cache.key(provider="groq", model="llama-3.1-8b-instant",
                    system="...", user="...", temperature=0.0)
    hit = cache.get(key)
    if hit is None:
        text = api.call(...)
        cache.put(key, text)
    else:
        text = hit
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import time
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# Current cache schema version — bump when changing table structure
_SCHEMA_VERSION = 1


class PromptCache:
    """
    SQLite-backed cache for LLM prompt/response pairs.

    Thread-safe for reads; uses WAL mode for concurrent writers.
    Each PromptCache instance holds its own connection — do NOT share
    instances across threads. Create one per thread if needed.

    Parameters
    ----------
    db_path : str
        Path to the SQLite database file. Created on first use.
    ttl_seconds : int
        Time-to-live for cache entries. Default 7 days. Expired entries
        are pruned on each get() call.

    Notes
    -----
    The cache stores the raw response text, not the ProviderResponse object.
    The provider sets cached=True on the returned ProviderResponse.
    """

    def __init__(
        self,
        db_path: str = "cache/prompt_cache.db",
        ttl_seconds: int = 7 * 24 * 3600,  # 7 days
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.ttl_seconds = ttl_seconds
        self._conn = self._open_connection()
        self._ensure_schema()

    # -----------------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------------

    def key(
        self,
        provider: str,
        model: str,
        system: str,
        user: str,
        temperature: float,
    ) -> str:
        """
        Compute a deterministic cache key for a (provider, model, prompt, temperature) tuple.

        Uses SHA-256 of the canonically serialized JSON — collision probability
        is astronomically low for any realistic prompt corpus.

        Returns a 16-character hex prefix (64 bits of the hash). Collisions
        are possible but acceptable for a development cache.
        """
        canonical = json.dumps(
            {
                "provider": provider,
                "model": model,
                "system": system.strip(),
                "user": user.strip(),
                "temperature": round(float(temperature), 4),
            },
            sort_keys=True,
            ensure_ascii=True,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]

    def get(self, key: str) -> Optional[str]:
        """
        Look up a cache entry by key.

        Returns the cached response text, or None on miss / expiry.
        Deletes the entry if it has expired (TTL exceeded).
        """
        now = time.time()
        cutoff = now - self.ttl_seconds

        try:
            row = self._conn.execute(
                "SELECT response_text, created_at FROM cache WHERE key = ?",
                (key,),
            ).fetchone()
        except sqlite3.Error as e:
            logger.warning("Cache get error: %s", e)
            return None

        if row is None:
            return None

        response_text, created_at = row

        if created_at < cutoff:
            # Expired — delete and return None
            try:
                self._conn.execute("DELETE FROM cache WHERE key = ?", (key,))
                self._conn.commit()
            except sqlite3.Error:
                pass
            return None

        logger.debug("Cache HIT: key=%s...", key[:8])
        return response_text

    def put(self, key: str, response_text: str) -> None:
        """
        Store a response in the cache.

        Uses INSERT OR REPLACE so re-calling with the same key refreshes
        the TTL without creating duplicates.
        """
        try:
            self._conn.execute(
                "INSERT OR REPLACE INTO cache (key, response_text, created_at) "
                "VALUES (?, ?, ?)",
                (key, response_text, time.time()),
            )
            self._conn.commit()
            logger.debug("Cache PUT: key=%s...", key[:8])
        except sqlite3.Error as e:
            logger.warning("Cache put error: %s", e)

    def stats(self) -> dict:
        """Return basic cache statistics."""
        try:
            total = self._conn.execute("SELECT COUNT(*) FROM cache").fetchone()[0]
            cutoff = time.time() - self.ttl_seconds
            active = self._conn.execute(
                "SELECT COUNT(*) FROM cache WHERE created_at > ?", (cutoff,)
            ).fetchone()[0]
            return {"total_entries": total, "active_entries": active, "db_path": str(self.db_path)}
        except sqlite3.Error:
            return {"error": "Cannot read cache stats"}

    def clear(self) -> int:
        """Delete all cache entries. Returns the number of deleted rows."""
        try:
            cursor = self._conn.execute("DELETE FROM cache")
            self._conn.commit()
            return cursor.rowcount
        except sqlite3.Error as e:
            logger.warning("Cache clear error: %s", e)
            return 0

    def close(self) -> None:
        """Close the SQLite connection."""
        try:
            self._conn.close()
        except sqlite3.Error:
            pass

    # -----------------------------------------------------------------------
    # Private helpers
    # -----------------------------------------------------------------------

    def _open_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL")    # Better concurrency
        conn.execute("PRAGMA synchronous=NORMAL")  # Faster writes, still safe
        return conn

    def _ensure_schema(self) -> None:
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS cache (
                key          TEXT PRIMARY KEY,
                response_text TEXT NOT NULL,
                created_at   REAL NOT NULL
            )
            """
        )
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS meta (
                key   TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
            """
        )
        self._conn.execute(
            "INSERT OR IGNORE INTO meta (key, value) VALUES ('schema_version', ?)",
            (str(_SCHEMA_VERSION),),
        )
        self._conn.commit()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Null cache (for when caching is disabled)
# ---------------------------------------------------------------------------

class NullCache:
    """
    Drop-in replacement when CACHE_RESPONSES=false (the default).
    Every get() returns None; put() is a no-op.
    Allows provider code to call cache.get()/put() unconditionally.
    """

    def key(self, **kwargs) -> str:
        return ""

    def get(self, key: str) -> Optional[str]:
        return None

    def put(self, key: str, response_text: str) -> None:
        pass

    def stats(self) -> dict:
        return {"caching": "disabled"}


def make_cache(enabled: bool = False, db_path: str = "cache/prompt_cache.db") -> "PromptCache | NullCache":
    """
    Factory: return a PromptCache if enabled, else a NullCache.

    Usage:
        from providers.cache import make_cache
        cache = make_cache(enabled=config.CACHE_RESPONSES)
    """
    if enabled:
        return PromptCache(db_path=db_path)
    return NullCache()
