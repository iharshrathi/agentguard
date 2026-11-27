"""Vector stores for long-term memory retrieval.

The built-in embedder is a deterministic hashed bag-of-words: it needs no model
download and works offline, which makes tests reproducible. It matches shared words, not
meaning. For semantic search swap in ChromaDB (``AGENTGUARD_VECTOR_BACKEND=chroma``) and,
ideally, a real embedding function.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Any

from agentguard.interfaces import VectorStore

SPACE = 2**20  # hash space for the sparse embedding: big enough that collisions are negligible
DENSE_DIM = 1024  # size of the dense vector handed to ChromaDB
_WORD = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from", "has", "have", "i",
        "in", "is", "it", "its", "of", "on", "or", "that", "the", "this", "to", "was", "what",
        "when", "where", "which", "who", "will", "with", "you", "your", "do", "does", "did", "me",
        "my", "we", "our", "they", "their",
    }
)


def sparse_embed(text: str) -> dict[int, float]:
    """Unit-length bag-of-words vector as ``{hashed word: weight}``."""
    vec: dict[int, float] = {}
    for word in _WORD.findall(text.lower()):
        if word in _STOPWORDS:
            continue
        index = int.from_bytes(hashlib.md5(word.encode()).digest()[:4], "big") % SPACE  # noqa: S324
        vec[index] = vec.get(index, 0.0) + 1.0
    norm = math.sqrt(sum(v * v for v in vec.values()))
    return {i: v / norm for i, v in vec.items()} if norm else vec


def cosine(a: dict[int, float], b: dict[int, float]) -> float:
    if len(a) > len(b):
        a, b = b, a
    return sum(weight * b.get(index, 0.0) for index, weight in a.items())


def embed(text: str, dim: int = DENSE_DIM) -> list[float]:
    """Dense version of the same embedding (for vector databases that need fixed-size vectors)."""
    dense = [0.0] * dim
    for index, weight in sparse_embed(text).items():
        dense[index % dim] += weight
    norm = math.sqrt(sum(v * v for v in dense))
    return [v / norm for v in dense] if norm else dense


class InMemoryVectorStore(VectorStore):
    def __init__(self) -> None:
        self._items: dict[str, tuple[dict[int, float], dict[str, Any]]] = {}

    def add(self, item_id: str, text: str, metadata: dict[str, Any]) -> None:
        self._items[item_id] = (sparse_embed(text), metadata)

    def search(self, query: str, k: int, where: dict[str, Any] | None = None) -> list[tuple[str, float]]:
        q = sparse_embed(query)
        scored = []
        for item_id, (vec, meta) in self._items.items():
            if where and any(meta.get(key) != value for key, value in where.items()):
                continue
            score = cosine(q, vec)
            if score > 0:
                scored.append((item_id, score))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:k]

    def delete(self, item_id: str) -> None:
        self._items.pop(item_id, None)


class ChromaVectorStore(VectorStore):
    """ChromaDB-backed store. Requires ``pip install agentguard[chroma]``."""

    def __init__(self, path: str, collection: str = "agentguard_memory"):
        import chromadb  # imported lazily so the base install stays light

        self._collection = chromadb.PersistentClient(path=path).get_or_create_collection(
            name=collection, metadata={"hnsw:space": "cosine"}, embedding_function=None
        )

    def add(self, item_id: str, text: str, metadata: dict[str, Any]) -> None:
        self._collection.upsert(
            ids=[item_id], embeddings=[embed(text)], documents=[text], metadatas=[metadata or {"_": 1}]
        )

    def search(self, query: str, k: int, where: dict[str, Any] | None = None) -> list[tuple[str, float]]:
        total = self._collection.count()
        if total == 0:
            return []
        chroma_where: dict[str, Any] | None = None
        if where:
            clauses = [{key: value} for key, value in where.items()]
            chroma_where = clauses[0] if len(clauses) == 1 else {"$and": clauses}
        result = self._collection.query(
            query_embeddings=[embed(query)], n_results=min(k, total), where=chroma_where
        )
        ids = result["ids"][0]
        distances = result["distances"][0]
        return [(i, 1.0 - d) for i, d in zip(ids, distances, strict=True)]  # cosine distance -> similarity

    def delete(self, item_id: str) -> None:
        self._collection.delete(ids=[item_id])
