"""Query-result caching with version-based invalidation.

Cache key = sha256(query, mode, k, rerank, index_version).
Every ingestion/deletion bumps `index_version`, so all stale entries
become unreachable instantly — no scan-and-delete, no stale reads.
Unreachable keys simply age out via TTL.
"""

from __future__ import annotations

import hashlib
import json
import time
from typing import Any, Protocol

import structlog

logger = structlog.get_logger(__name__)

_VERSION_KEY = "retrieval:index_version"


class Cache(Protocol):
    def get(self, key: str) -> Any | None: ...
    def set(self, key: str, value: Any, ttl: int) -> None: ...
    def incr(self, key: str) -> int: ...
    def get_int(self, key: str) -> int: ...


class InMemoryCache:
    def __init__(self) -> None:
        self._data: dict[str, tuple[float, Any]] = {}
        self._counters: dict[str, int] = {}

    def get(self, key: str) -> Any | None:
        item = self._data.get(key)
        if item is None:
            return None
        expires, value = item
        if time.monotonic() > expires:
            del self._data[key]
            return None
        return value

    def set(self, key: str, value: Any, ttl: int) -> None:
        self._data[key] = (time.monotonic() + ttl, value)

    def incr(self, key: str) -> int:
        self._counters[key] = self._counters.get(key, 0) + 1
        return self._counters[key]

    def get_int(self, key: str) -> int:
        return self._counters.get(key, 0)


class RedisCache:
    def __init__(self, url: str) -> None:
        import redis

        self._r = redis.Redis.from_url(url, decode_responses=True)
        self._r.ping()
        logger.info("redis_connected", url=url)

    def get(self, key: str) -> Any | None:
        raw = self._r.get(key)
        return json.loads(raw) if raw else None

    def set(self, key: str, value: Any, ttl: int) -> None:
        self._r.setex(key, ttl, json.dumps(value))

    def incr(self, key: str) -> int:
        return int(self._r.incr(key))

    def get_int(self, key: str) -> int:
        raw = self._r.get(key)
        return int(raw) if raw else 0


class NullCache:
    def get(self, key: str) -> Any | None:
        return None

    def set(self, key: str, value: Any, ttl: int) -> None:
        pass

    def incr(self, key: str) -> int:
        return 0

    def get_int(self, key: str) -> int:
        return 0


class SearchCache:
    """Domain wrapper: builds versioned keys and exposes invalidation."""

    def __init__(self, cache: Cache, ttl: int = 300) -> None:
        self._cache = cache
        self._ttl = ttl

    def key(self, query: str, mode: str, top_k: int, rerank: bool) -> str:
        version = self._cache.get_int(_VERSION_KEY)
        payload = json.dumps(
            {"q": query, "mode": mode, "k": top_k, "r": rerank, "v": version},
            sort_keys=True,
        )
        return "retrieval:search:" + hashlib.sha256(payload.encode()).hexdigest()

    def get(self, key: str) -> Any | None:
        return self._cache.get(key)

    def set(self, key: str, value: Any) -> None:
        self._cache.set(key, value, self._ttl)

    def invalidate_all(self) -> None:
        self._cache.incr(_VERSION_KEY)

    @property
    def index_version(self) -> int:
        return self._cache.get_int(_VERSION_KEY)


def build_cache(backend: str, redis_url: str, ttl: int) -> SearchCache:
    if backend == "redis":
        return SearchCache(RedisCache(redis_url), ttl)
    if backend == "memory":
        return SearchCache(InMemoryCache(), ttl)
    if backend == "none":
        return SearchCache(NullCache(), ttl)
    raise ValueError(f"Unknown cache backend: {backend}")
