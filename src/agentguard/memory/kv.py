"""Key-value stores for short-term memory: in-process by default, Redis in production."""

from __future__ import annotations

import logging
import time

from agentguard.interfaces import KeyValueStore

log = logging.getLogger(__name__)


class InMemoryKV(KeyValueStore):
    def __init__(self) -> None:
        self._data: dict[str, tuple[str, float | None]] = {}

    def set(self, key: str, value: str, ttl_s: float | None = None) -> None:
        self._data[key] = (value, time.monotonic() + ttl_s if ttl_s else None)

    def get(self, key: str) -> str | None:
        item = self._data.get(key)
        if item is None:
            return None
        value, expires = item
        if expires is not None and time.monotonic() > expires:
            del self._data[key]
            return None
        return value

    def delete(self, key: str) -> None:
        self._data.pop(key, None)


class RedisKV(KeyValueStore):
    def __init__(self, url: str):
        import redis  # lazy import: only needed when Redis is configured

        self._client = redis.Redis.from_url(url, decode_responses=True)
        self._client.ping()  # fail fast if Redis is unreachable

    def set(self, key: str, value: str, ttl_s: float | None = None) -> None:
        self._client.set(key, value, ex=int(ttl_s) if ttl_s else None)

    def get(self, key: str) -> str | None:
        return self._client.get(key)

    def delete(self, key: str) -> None:
        self._client.delete(key)


def build_kv(redis_url: str) -> KeyValueStore:
    if redis_url:
        try:
            return RedisKV(redis_url)
        except Exception as exc:  # noqa: BLE001 - any connection problem -> degrade, loudly
            log.warning("Redis unavailable (%s); using in-process short-term memory", exc)
    return InMemoryKV()
