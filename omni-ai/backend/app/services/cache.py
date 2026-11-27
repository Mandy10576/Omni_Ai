"""Tiny cache with Redis if available, else in-memory fallback (same API)."""
import json
import logging
import time
from threading import Lock

from app.core.config import get_settings

log = logging.getLogger("omniai.cache")


class Cache:
    def __init__(self) -> None:
        self._mem: dict[str, tuple[float | None, str]] = {}
        self._lock = Lock()
        self._redis = None
        url = get_settings().redis_url
        if url:
            try:
                import redis

                r = redis.Redis.from_url(url, decode_responses=True, socket_connect_timeout=1)
                r.ping()
                self._redis = r
                log.info("Cache: using Redis")
            except Exception as exc:  # noqa: BLE001
                log.warning("Redis unavailable (%s) - using in-memory cache", exc)

    @property
    def backend(self) -> str:
        return "redis" if self._redis else "memory"

    def get(self, key: str):
        if self._redis:
            raw = self._redis.get(key)
            return json.loads(raw) if raw is not None else None
        with self._lock:
            item = self._mem.get(key)
            if not item:
                return None
            exp, raw = item
            if exp is not None and exp < time.time():
                del self._mem[key]
                return None
            return json.loads(raw)

    def set(self, key: str, value, ttl: int | None = None) -> None:
        raw = json.dumps(value)
        if self._redis:
            self._redis.set(key, raw, ex=ttl)
            return
        with self._lock:
            self._mem[key] = (time.time() + ttl if ttl else None, raw)

    def incr(self, key: str, ttl: int) -> int:
        """Counter with expiry - used for rate limiting."""
        if self._redis:
            n = self._redis.incr(key)
            if n == 1:
                self._redis.expire(key, ttl)
            return int(n)
        with self._lock:
            exp, raw = self._mem.get(key, (None, "0"))
            if exp is not None and exp < time.time():
                exp, raw = None, "0"
            n = int(raw) + 1
            self._mem[key] = (exp or time.time() + ttl, str(n))
            return n

    def delete(self, key: str) -> None:
        if self._redis:
            self._redis.delete(key)
        else:
            with self._lock:
                self._mem.pop(key, None)


_cache: Cache | None = None


def get_cache() -> Cache:
    global _cache
    if _cache is None:
        _cache = Cache()
    return _cache
