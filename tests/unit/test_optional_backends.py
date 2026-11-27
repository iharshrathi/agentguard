"""Optional backends (Redis, ChromaDB). Skipped automatically when the package is missing."""

from __future__ import annotations

import pytest

from agentguard.memory.kv import RedisKV, build_kv
from agentguard.memory.vector import ChromaVectorStore, InMemoryVectorStore


def test_redis_kv_roundtrip_and_ttl(monkeypatch):
    fakeredis = pytest.importorskip("fakeredis")
    import redis

    server = fakeredis.FakeServer()
    monkeypatch.setattr(redis.Redis, "from_url",
                        lambda url, **kw: fakeredis.FakeRedis(server=server, decode_responses=True))
    kv = RedisKV("redis://unused")
    kv.set("k", "v", ttl_s=60)
    assert kv.get("k") == "v"
    kv.delete("k")
    assert kv.get("k") is None


def test_unreachable_redis_degrades_to_in_memory_store(caplog):
    pytest.importorskip("redis")
    kv = build_kv("redis://127.0.0.1:1/0")  # nothing listens on port 1
    kv.set("a", "b")
    assert kv.get("a") == "b" and "Redis unavailable" in caplog.text


@pytest.mark.parametrize("make_store", ["memory", "chroma"])
def test_vector_stores_share_behaviour(make_store, tmp_path):
    if make_store == "chroma":
        pytest.importorskip("chromadb")
        store = ChromaVectorStore(str(tmp_path / "chroma"), collection="agentguard_test")
    else:
        store = InMemoryVectorStore()
    store.add("1", "The production database is PostgreSQL", {"agent": "a"})
    store.add("2", "Alice likes morning meetings", {"agent": "a"})
    store.add("3", "The production database is MySQL", {"agent": "b"})

    hits = store.search("which database is used in production", 3, where={"agent": "a"})
    assert hits[0][0] == "1" and hits[0][1] > 0.3
    assert "3" not in [i for i, _ in hits]  # metadata filter keeps agents apart
    assert store.search("production database", 3, where={"agent": "a", "missing": 1}) == []
    store.delete("1")
    assert "1" not in [i for i, _ in store.search("production database", 3, where={"agent": "a"})]
