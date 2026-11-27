from __future__ import annotations

import logging

from agentguard.config import Settings
from agentguard.interfaces import VectorStore
from agentguard.memory.vector import ChromaVectorStore, InMemoryVectorStore

log = logging.getLogger(__name__)


def build_vector_store(settings: Settings) -> VectorStore:
    if settings.vector_backend == "chroma":
        try:
            return ChromaVectorStore(settings.chroma_path)
        except ImportError:
            log.warning("chromadb is not installed; falling back to the in-memory vector store")
    return InMemoryVectorStore()
