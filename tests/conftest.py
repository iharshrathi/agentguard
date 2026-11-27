"""Shared fixtures. Every test gets a fresh in-memory database and workspace."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from agentguard.config import Settings
from agentguard.container import Container, build_container
from agentguard.models import AgentSpec, RunLimits
from agentguard.reliability.manager import RecoveryConfig
from agentguard.reliability.retry import RetryPolicy

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        database_url="sqlite://",
        workspace_dir=str(tmp_path / "workspace"),
        benchmarks_dir=str(ROOT / "benchmarks"),
        approval_poll_s=0.01,
        approval_timeout_s=5.0,
        api_keys="",
        _env_file=None,  # never read a developer's local .env during tests
    )


@pytest.fixture
def container(settings: Settings) -> Container:
    fast_retries = RecoveryConfig(retry=RetryPolicy(max_attempts=3, base_delay_s=0.0, jitter=0.0))
    c = build_container(settings, fast_retries)
    yield c
    c.close()


Register = Callable[..., AgentSpec]


@pytest.fixture
def register(container: Container) -> Register:
    """``register("name", script, tools=[...])`` -> an agent that replays ``script``."""

    def _register(
        name: str, script: list[Any], *, tools: tuple[str, ...] = ("calculator",),
        role: str = "reader", limits: RunLimits | None = None, config: dict[str, Any] | None = None,
        model: str = "mock-model",
    ) -> AgentSpec:
        spec = AgentSpec(
            name=name, provider="mock", model=model, role=role, allowed_tools=list(tools),
            limits=limits or RunLimits(), config={"script": script, **(config or {})},
        )
        return container.agents.register(spec)

    return _register


def calc(expression: str) -> dict[str, Any]:
    return {"tool": "calculator", "args": {"expression": expression}}


def final(answer: str) -> dict[str, Any]:
    return {"final_answer": answer}
