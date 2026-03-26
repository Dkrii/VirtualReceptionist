"""
app/services/cache.py
─────────────────────
Redis Cache Service dengan graceful fallback ke in-process LRU dict.

Jika Redis tidak berjalan / tidak dikonfigurasi, sistem tetap berjalan
menggunakan `_InProcessCache` (dict-based LRU) sehingga tidak ada
hard-dependency ke Redis.

Penggunaan:
    cache = RedisCacheService(url="redis://localhost:6379/0", enabled=True)
    await cache.set("key", "value", ttl=300)
    val = await cache.get("key")        # None jika miss / expired
    ok, msg = await cache.health_check()
"""
from __future__ import annotations

from fnmatch import fnmatch
import json
import logging
import time
from collections import OrderedDict
from typing import Any

logger = logging.getLogger(__name__)


# ── In-process fallback ───────────────────────────────────────────────────────

class _InProcessCache:
    """Simple TTL-aware LRU dict — dipakai saat Redis tidak tersedia."""

    def __init__(self, maxsize: int = 512) -> None:
        self._maxsize = maxsize
        self._store: OrderedDict[str, tuple[Any, float]] = OrderedDict()  # key → (value, expire_at)

    def get(self, key: str) -> Any | None:
        entry = self._store.get(key)
        if entry is None:
            return None
        value, expire_at = entry
        if expire_at > 0 and time.monotonic() > expire_at:
            self._store.pop(key, None)
            return None
        self._store.move_to_end(key)
        return value

    def set(self, key: str, value: Any, ttl: int = 0) -> None:
        expire_at = (time.monotonic() + ttl) if ttl > 0 else 0.0
        if key in self._store:
            self._store.move_to_end(key)
        elif len(self._store) >= self._maxsize:
            self._store.popitem(last=False)
        self._store[key] = (value, expire_at)

    def delete(self, key: str) -> None:
        self._store.pop(key, None)

    def flush(self) -> None:
        self._store.clear()

    def delete_matching(self, pattern: str) -> int:
        matched_keys = [key for key in list(self._store.keys()) if fnmatch(key, pattern)]
        for key in matched_keys:
            self._store.pop(key, None)
        return len(matched_keys)

    def __len__(self) -> int:
        return len(self._store)


# ── Redis backend ─────────────────────────────────────────────────────────────

class RedisCacheService:
    """
    Async Redis cache dengan transparent fallback ke in-process dict.

    Jika `enabled=False` atau koneksi Redis gagal, semua operasi
    diteruskan ke `_InProcessCache` tanpa error.
    """

    def __init__(
        self,
        url: str = "redis://localhost:6379/0",
        enabled: bool = False,
        default_ttl: int = 300,
        max_in_process: int = 512,
    ) -> None:
        self.url = url
        self.enabled = bool(enabled)
        self.default_ttl = max(1, int(default_ttl))
        self._redis: Any = None           # redis.asyncio.Redis instance
        self._fallback = _InProcessCache(maxsize=max_in_process)
        self._use_fallback: bool = not self.enabled

    # ── Lifecycle ──────────────────────────────────────────────────────────────

    async def connect(self) -> None:
        """Coba connect ke Redis. Gagal gracefully ke fallback."""
        if not self.enabled:
            self._use_fallback = True
            logger.info("cache: Redis disabled — using in-process fallback")
            return
        try:
            import redis.asyncio as aioredis  # type: ignore
            client = aioredis.from_url(
                self.url,
                encoding="utf-8",
                decode_responses=True,
                socket_connect_timeout=2,
            )
            await client.ping()
            self._redis = client
            self._use_fallback = False
            logger.info("cache: Redis connected (%s)", self.url)
        except Exception as exc:
            logger.warning("cache: Redis not available (%s) — fallback to in-process", exc)
            self._use_fallback = True

    async def close(self) -> None:
        if self._redis is not None:
            try:
                await self._redis.aclose()
            except Exception:
                pass
            self._redis = None

    # ── Core ops ───────────────────────────────────────────────────────────────

    async def get(self, key: str) -> Any | None:
        """Ambil nilai dari cache. Returns None jika miss."""
        if self._use_fallback or self._redis is None:
            return self._fallback.get(key)
        try:
            raw = await self._redis.get(key)
            if raw is None:
                return None
            return json.loads(raw)
        except Exception as exc:
            logger.debug("cache.get error %s — falling back", exc)
            return self._fallback.get(key)

    async def set(self, key: str, value: Any, ttl: int | None = None) -> None:
        """Simpan nilai ke cache dengan TTL (detik). 0 = no expiry."""
        effective_ttl = ttl if ttl is not None else self.default_ttl

        if self._use_fallback or self._redis is None:
            self._fallback.set(key, value, effective_ttl)
            return
        try:
            serialized = json.dumps(value, ensure_ascii=False, default=str)
            if effective_ttl > 0:
                await self._redis.setex(key, effective_ttl, serialized)
            else:
                await self._redis.set(key, serialized)
            # Juga simpan di fallback untuk local read-through speed
            self._fallback.set(key, value, effective_ttl)
        except Exception as exc:
            logger.debug("cache.set error %s — writing to fallback only", exc)
            self._fallback.set(key, value, effective_ttl)

    async def delete(self, key: str) -> None:
        """Hapus key dari cache."""
        self._fallback.delete(key)
        if not self._use_fallback and self._redis is not None:
            try:
                await self._redis.delete(key)
            except Exception:
                pass

    async def flush_pattern(self, pattern: str) -> int:
        """Hapus semua keys yang match pattern. Hanya Redis mode."""
        removed = self._fallback.delete_matching(pattern)
        if self._use_fallback or self._redis is None:
            return removed
        try:
            keys = []
            async for key in self._redis.scan_iter(match=pattern):
                keys.append(key)
            if keys:
                await self._redis.delete(*keys)
            return removed + len(keys)
        except Exception:
            return removed

    # ── Health ─────────────────────────────────────────────────────────────────

    async def health_check(self) -> tuple[bool, str]:
        """Returns (ok, detail_message)."""
        if not self.enabled:
            return True, f"cache disabled — in-process fallback active ({len(self._fallback)} items)"

        if self._use_fallback:
            return False, (
                f"redis unreachable ({self.url}) — "
                f"in-process fallback active ({len(self._fallback)} items)"
            )

        try:
            assert self._redis is not None
            await self._redis.ping()
            info = await self._redis.info("memory")
            used_mb = round(int(info.get("used_memory", 0)) / 1024 / 1024, 2)
            return True, f"redis connected ({self.url}, mem={used_mb}MB)"
        except Exception as exc:
            self._use_fallback = True
            return False, f"redis ping failed: {exc}"
