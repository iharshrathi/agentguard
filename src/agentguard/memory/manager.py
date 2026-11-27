"""Memory Manager: short-term (per run) and long-term (per agent, searchable) memory."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from agentguard.interfaces import KeyValueStore, VectorStore
from agentguard.storage.store import Store
from agentguard.utils import now

SHORT_TERM_TTL_S = 60 * 60 * 24


@dataclass
class RecalledMemory:
    id: str
    content: str
    score: float
    age_s: float


class MemoryManager:
    def __init__(
        self, store: Store, vectors: VectorStore, kv: KeyValueStore,
        ttl_s: float = 60 * 60 * 24 * 30, min_score: float = 0.25,
    ):
        self.store = store
        self.vectors = vectors
        self.kv = kv
        self.ttl_s = ttl_s
        self.min_score = min_score

    # ---- long-term memory ------------------------------------------------
    def load(self) -> int:
        """Rebuild the vector index from the database (call once at startup)."""
        rows = self.store.list_memories()
        for row in rows:
            self.vectors.add(row["id"], row["content"], {"agent": row["agent"], "kind": row["kind"]})
        return len(rows)

    def remember(
        self, agent: str, content: str, kind: str = "fact", meta: dict[str, Any] | None = None
    ) -> str:
        memory_id = self.store.add_memory(agent, content, kind, meta)
        self.vectors.add(memory_id, content, {"agent": agent, "kind": kind})
        return memory_id

    def forget(self, memory_id: str) -> bool:
        self.vectors.delete(memory_id)
        return self.store.delete_memory(memory_id)

    def recall(
        self, agent: str, query: str, k: int = 3,
        min_score: float | None = None, max_age_s: float | None = None,
    ) -> list[RecalledMemory]:
        """Return relevant memories, filtering out weak matches, expired items and duplicates."""
        threshold = self.min_score if min_score is None else min_score
        max_age = self.ttl_s if max_age_s is None else max_age_s
        current = now()
        results: list[RecalledMemory] = []
        seen: set[str] = set()
        for memory_id, score in self.vectors.search(query, k * 3, where={"agent": agent}):
            if score < threshold:
                continue
            row = self.store.get_memory(memory_id)
            if row is None:  # deleted since it was indexed
                continue
            age = current - row["created_at"]
            expires_at = (row.get("meta") or {}).get("expires_at")
            if age > max_age or (expires_at is not None and current > expires_at):
                continue
            key = " ".join(row["content"].lower().split())
            if key in seen:
                continue
            seen.add(key)
            results.append(RecalledMemory(memory_id, row["content"], round(score, 3), age))
            if len(results) >= k:
                break
        return results

    # ---- short-term memory (the working conversation of one run) ----------
    def save_short_term(self, run_id: str, messages: list[dict[str, Any]]) -> None:
        self.kv.set(f"agentguard:run:{run_id}:messages", json.dumps(messages), SHORT_TERM_TTL_S)

    def load_short_term(self, run_id: str) -> list[dict[str, Any]] | None:
        raw = self.kv.get(f"agentguard:run:{run_id}:messages")
        return json.loads(raw) if raw else None

    def clear_short_term(self, run_id: str) -> None:
        self.kv.delete(f"agentguard:run:{run_id}:messages")
