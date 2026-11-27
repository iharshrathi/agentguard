"""The small set of interfaces modules use to talk to each other.

Anything that implements these can be swapped in: a different LLM provider, a different
vector database, a different orchestration framework.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, Field

from agentguard.models import AgentContext, Decision, Usage


class LLMResponse(BaseModel):
    text: str
    usage: Usage = Field(default_factory=Usage)
    model: str = ""


class LLMProvider(ABC):
    """A chat-completion backend."""

    name: str = "base"

    @abstractmethod
    async def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        metadata: dict[str, Any] | None = None,
    ) -> LLMResponse:
        """Return the model's reply. Raise ``LLMError`` on failure."""


class AgentAdapter(ABC):
    """The one interface every agent, whatever framework built it, must implement."""

    def system_prompt(self, tools: list[dict[str, Any]]) -> str:  # noqa: ARG002
        """Optional: the system prompt the harness should budget for. Default: none."""
        return ""

    @abstractmethod
    async def decide(self, ctx: AgentContext) -> Decision:
        """Look at the context and return the next decision (tool call or final answer)."""


class VectorStore(ABC):
    @abstractmethod
    def add(self, item_id: str, text: str, metadata: dict[str, Any]) -> None: ...

    @abstractmethod
    def search(
        self, query: str, k: int, where: dict[str, Any] | None = None
    ) -> list[tuple[str, float]]:
        """Return ``[(item_id, similarity 0..1)]`` best first."""

    @abstractmethod
    def delete(self, item_id: str) -> None: ...


class KeyValueStore(ABC):
    @abstractmethod
    def set(self, key: str, value: str, ttl_s: float | None = None) -> None: ...

    @abstractmethod
    def get(self, key: str) -> str | None: ...

    @abstractmethod
    def delete(self, key: str) -> None: ...
