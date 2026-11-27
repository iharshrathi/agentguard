from __future__ import annotations

import pytest

from agentguard.context.manager import ContextManager
from agentguard.errors import ContextOverflow
from agentguard.memory.kv import InMemoryKV
from agentguard.memory.manager import MemoryManager
from agentguard.memory.vector import InMemoryVectorStore, cosine, embed, sparse_embed
from agentguard.storage.store import Store, memories_t
from agentguard.utils import count_tokens


def msgs(*pairs):
    """('task', text) / ('decision', text) / ('obs', text, sig)"""
    out = []
    for kind, text, *rest in pairs:
        role = "assistant" if kind == "decision" else "user"
        entry = {"role": role, "content": text, "kind": {"obs": "observation"}.get(kind, kind)}
        if rest:
            entry.update(sig=rest[0], tool="t")
        out.append(entry)
    return out


class TestContextManager:
    def test_short_conversation_is_untouched(self):
        ctx = ContextManager(max_context_tokens=4000)
        result = ctx.build("sys", msgs(("task", "do it"), ("decision", "d1"), ("obs", "o1", "s1")), [])
        assert [m["content"] for m in result.messages] == ["do it", "d1", "o1"]
        assert result.dropped == 0

    def test_old_messages_dropped_newest_kept(self):
        ctx = ContextManager(max_context_tokens=700, reserve_output_tokens=100)
        history = [("task", "task")]
        for i in range(10):
            history += [("decision", f"decision {i}"), ("obs", f"result {i} " + "x" * 400, f"s{i}")]
        result = ctx.build("sys", msgs(*history), [])
        assert result.dropped > 0
        assert result.messages[-1]["content"].startswith("result 9")
        assert "omitted" in result.messages[0]["content"]
        assert result.tokens <= 700

    def test_overflow_when_task_alone_does_not_fit(self):
        ctx = ContextManager(max_context_tokens=100, reserve_output_tokens=10)
        with pytest.raises(ContextOverflow):
            ctx.build("s" * 1000, msgs(("task", "t")), [])

    def test_long_observation_truncated(self):
        ctx = ContextManager(max_context_tokens=8000, max_message_tokens=50)
        result = ctx.build("sys", msgs(("task", "t"), ("obs", "y" * 5000, "s")), [])
        assert "[truncated]" in result.messages[1]["content"] and result.truncated == 1

    def test_duplicate_observations_keep_only_latest(self):
        ctx = ContextManager()
        result = ctx.build("sys", msgs(("task", "t"), ("obs", "old value", "same"),
                                        ("decision", "again"), ("obs", "new value", "same")), [])
        contents = [m["content"] for m in result.messages]
        assert "old value" not in " ".join(contents) and "new value" in contents
        assert any("omitted" in c for c in contents)

    def test_memories_added_within_budget(self):
        ctx = ContextManager(max_context_tokens=4000)
        result = ctx.build("sys", msgs(("task", "t")), ["fact one", "fact two"])
        assert "fact one" in result.messages[0]["content"]
        assert result.memories_used == ["fact one", "fact two"]

    def test_memories_dropped_before_task_overflows(self):
        ctx = ContextManager(max_context_tokens=300, reserve_output_tokens=50, memory_fraction=0.5)
        result = ctx.build("sys", msgs(("task", "t")), ["m" * 2000])
        assert result.memories_used == [] and result.messages[0]["content"] == "t"

    def test_single_giant_latest_message_is_squeezed(self):
        ctx = ContextManager(max_context_tokens=400, reserve_output_tokens=50, max_message_tokens=10_000)
        result = ctx.build("sys", msgs(("task", "t"), ("obs", "z" * 20_000, "s")), [])
        assert count_tokens(result.messages[1]["content"]) < 400


@pytest.fixture
def memory():
    store = Store("sqlite://")
    store.create_all()
    return MemoryManager(store, InMemoryVectorStore(), InMemoryKV(), ttl_s=1000, min_score=0.2)


class TestMemory:
    def test_embedding_matches_shared_words(self):
        a = sparse_embed("the deploy pipeline failed on staging")
        b = sparse_embed("staging deploy pipeline is broken")
        c = sparse_embed("chocolate cake recipe")
        assert cosine(a, b) > 0.4 and cosine(a, c) == 0.0

    def test_dense_embedding_is_unit_length(self):
        vec = embed("deploy the staging pipeline")
        assert len(vec) == 1024 and abs(sum(v * v for v in vec) - 1.0) < 1e-9

    def test_recall_relevant_only(self, memory):
        memory.remember("a1", "The production database is PostgreSQL 16")
        memory.remember("a1", "Alice prefers morning meetings")
        found = memory.recall("a1", "which database does production use?")
        assert [m.content for m in found] == ["The production database is PostgreSQL 16"]

    def test_irrelevant_query_returns_nothing(self, memory):
        memory.remember("a1", "The production database is PostgreSQL 16")
        assert memory.recall("a1", "chocolate cake recipe") == []

    def test_agents_are_isolated(self, memory):
        memory.remember("a1", "secret code is 1234")
        assert memory.recall("a2", "what is the secret code") == []

    def test_outdated_memories_ignored(self, memory):
        mid = memory.remember("a1", "old policy: refunds within 30 days")
        memory.store._update(memories_t, memories_t.c.id == mid, {"created_at": 0.0})  # ttl is 1000s
        assert memory.recall("a1", "refunds policy days") == []

    def test_explicit_expiry(self, memory):
        memory.remember("a1", "promo code SAVE10 is active", meta={"expires_at": 1.0})
        assert memory.recall("a1", "promo code SAVE10") == []

    def test_duplicates_collapsed(self, memory):
        memory.remember("a1", "Deploys happen on Tuesdays")
        memory.remember("a1", "deploys   happen on tuesdays")
        assert len(memory.recall("a1", "when do deploys happen on tuesdays")) == 1

    def test_forget(self, memory):
        mid = memory.remember("a1", "temporary fact about invoices")
        assert memory.forget(mid)
        assert memory.recall("a1", "fact about invoices") == []

    def test_index_rebuilt_from_database(self, memory):
        memory.remember("a1", "The office wifi password rotates monthly")
        fresh = MemoryManager(memory.store, InMemoryVectorStore(), InMemoryKV(), min_score=0.2)
        assert fresh.load() == 1
        assert fresh.recall("a1", "wifi password rotates")

    def test_short_term_roundtrip(self, memory):
        memory.save_short_term("r1", [{"role": "user", "content": "hi"}])
        assert memory.load_short_term("r1") == [{"role": "user", "content": "hi"}]
        memory.clear_short_term("r1")
        assert memory.load_short_term("r1") is None
