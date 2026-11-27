"""Build an LLM provider from an agent's registration (provider name + config)."""

from __future__ import annotations

from agentguard.config import Settings
from agentguard.errors import ConfigurationError
from agentguard.interfaces import LLMProvider
from agentguard.llm.gemini_provider import GeminiProvider
from agentguard.llm.mock import ScriptedLLM, SimulatedLLM
from agentguard.llm.openai_provider import OpenAIProvider
from agentguard.models import AgentSpec

KNOWN_PROVIDERS = ("openai", "gemini", "mock", "simulated")


def build_provider(spec: AgentSpec, settings: Settings) -> LLMProvider:
    name = spec.provider.lower()
    timeout = spec.limits.llm_timeout_s
    if name == "openai":
        if not settings.openai_api_key:
            raise ConfigurationError("OPENAI_API_KEY is not set")
        return OpenAIProvider(settings.openai_api_key, settings.openai_base_url, timeout)
    if name == "gemini":
        if not settings.gemini_api_key:
            raise ConfigurationError("GEMINI_API_KEY is not set")
        return GeminiProvider(settings.gemini_api_key, settings.gemini_base_url, timeout)
    if name == "mock":
        return ScriptedLLM(spec.config.get("script", []))
    if name == "simulated":
        return SimulatedLLM(
            error_rate=float(spec.config.get("error_rate", 0.0)), seed=int(spec.config.get("seed", 0))
        )
    raise ConfigurationError(f"Unknown provider '{spec.provider}'. Known: {', '.join(KNOWN_PROVIDERS)}")
