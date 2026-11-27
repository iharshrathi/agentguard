"""Adapters that let ANY orchestration framework plug into the harness.

The contract is tiny: given the context, return the NEXT decision (a tool call or a final
answer). The harness, not the framework, executes tools and enforces every guardrail.
"""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Callable
from typing import Any

from agentguard.adapters.protocol import parse_decision
from agentguard.errors import InvalidDecision
from agentguard.interfaces import AgentAdapter
from agentguard.models import AgentContext, Decision, Usage


def normalize(result: Any) -> Decision:
    """Accept a ``Decision``, a dict, or a JSON string and return a ``Decision``."""
    if isinstance(result, Decision):
        return result
    if isinstance(result, (dict, str)):
        return parse_decision(result)
    raise InvalidDecision(f"Agent returned unsupported type {type(result).__name__}")


class CallableAgent(AgentAdapter):
    """Wrap a plain function ``fn(ctx) -> Decision | dict | str`` (sync or async)."""

    def __init__(self, fn: Callable[[AgentContext], Any], system_prompt: str = ""):
        self.fn = fn
        self._system_prompt = system_prompt

    def system_prompt(self, tools: list[dict[str, Any]]) -> str:  # noqa: ARG002
        return self._system_prompt

    async def decide(self, ctx: AgentContext) -> Decision:
        if inspect.iscoroutinefunction(self.fn):
            result = await self.fn(ctx)
        else:
            result = await asyncio.to_thread(self.fn, ctx)
        return normalize(result)


class LangGraphAdapter(AgentAdapter):
    """Wrap a compiled LangGraph graph (or anything with ``ainvoke``/``invoke``).

    The graph receives ``{"task", "messages", "tools", "memories", "step"}`` and must return a
    state containing ``decision`` (``{"tool": ..., "args": ...}`` or ``{"final_answer": ...}``).
    It may also return ``usage`` as ``{"input_tokens": n, "output_tokens": n}``.
    This module does not import langgraph, so the harness works without it installed.
    """

    def __init__(self, graph: Any, decision_key: str = "decision", system_prompt: str = ""):
        self.graph = graph
        self.decision_key = decision_key
        self._system_prompt = system_prompt

    def system_prompt(self, tools: list[dict[str, Any]]) -> str:  # noqa: ARG002
        return self._system_prompt

    async def decide(self, ctx: AgentContext) -> Decision:
        graph_input = {
            "task": ctx.task, "messages": ctx.messages, "tools": ctx.tools,
            "memories": ctx.memories, "step": ctx.step,
        }
        if hasattr(self.graph, "ainvoke"):
            output = await self.graph.ainvoke(graph_input)
        else:
            output = await asyncio.to_thread(self.graph.invoke, graph_input)
        raw = output.get(self.decision_key) if isinstance(output, dict) else None
        if raw is None:
            raise InvalidDecision(f"The graph did not set '{self.decision_key}' in its output state")
        decision = normalize(raw)
        if isinstance(output.get("usage"), dict):
            decision.usage = Usage(**output["usage"])
        return decision
