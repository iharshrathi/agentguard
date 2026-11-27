"""Agent Registry: stores agent specs (database) and keeps live adapters (memory)."""

from __future__ import annotations

import logging

from agentguard.adapters.factory import build_adapter
from agentguard.config import Settings
from agentguard.errors import AgentNotAvailable, AgentNotFound, ConfigurationError
from agentguard.interfaces import AgentAdapter
from agentguard.models import AgentSpec
from agentguard.storage.store import Store
from agentguard.tools.registry import ToolRegistry

log = logging.getLogger(__name__)


class AgentRegistry:
    def __init__(self, store: Store, tools: ToolRegistry, settings: Settings):
        self.store = store
        self.tools = tools
        self.settings = settings
        self._adapters: dict[str, AgentAdapter] = {}

    def register(self, spec: AgentSpec, adapter: AgentAdapter | None = None) -> AgentSpec:
        """Register (or update) an agent. Without ``adapter`` a native LLM agent is built."""
        unknown = [t for t in spec.allowed_tools if t != "*" and not self.tools.has(t)]
        if unknown:
            raise ConfigurationError(f"allowed_tools contains unknown tools: {', '.join(unknown)}")
        self._adapters[spec.name] = adapter or build_adapter(spec, self.settings)
        self.store.upsert_agent(spec)
        return spec

    def get_spec(self, name: str) -> AgentSpec:
        spec = self.store.get_agent(name)
        if spec is None:
            raise AgentNotFound(f"Agent '{name}' is not registered")
        return spec

    def get_adapter(self, name: str) -> AgentAdapter:
        adapter = self._adapters.get(name)
        if adapter is None:
            self.get_spec(name)  # raises AgentNotFound if it does not exist at all
            raise AgentNotAvailable(
                f"Agent '{name}' is stored but its code is not loaded in this process. "
                "Re-register it from Python."
            )
        return adapter

    def list(self) -> list[AgentSpec]:
        return self.store.list_agents()

    def is_loaded(self, name: str) -> bool:
        return name in self._adapters

    def unregister(self, name: str) -> bool:
        self._adapters.pop(name, None)
        return self.store.delete_agent(name)

    def load_from_store(self) -> int:
        """Rebuild adapters for native agents after a restart. Returns how many were loaded."""
        loaded = 0
        for spec in self.store.list_agents():
            try:
                self._adapters[spec.name] = build_adapter(spec, self.settings)
                loaded += 1
            except (AgentNotAvailable, ConfigurationError) as exc:
                log.warning("Agent '%s' not loaded: %s", spec.name, exc)
        return loaded
