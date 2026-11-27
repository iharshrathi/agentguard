from __future__ import annotations

from agentguard.adapters.native import LLMAgentAdapter
from agentguard.config import Settings
from agentguard.errors import AgentNotAvailable
from agentguard.interfaces import AgentAdapter
from agentguard.llm.factory import build_provider
from agentguard.models import AgentSpec


def build_adapter(spec: AgentSpec, settings: Settings) -> AgentAdapter:
    """Create the adapter for an agent registered through the API (native agents only)."""
    if spec.framework == "native":
        return LLMAgentAdapter(spec, build_provider(spec, settings))
    raise AgentNotAvailable(
        f"Framework '{spec.framework}' agents contain your code, so they must be registered from "
        "Python with registry.register(spec, adapter=...). See examples/."
    )
