"""Native agent: a plain ReAct-style loop driven by any ``LLMProvider``."""

from __future__ import annotations

from typing import Any

from agentguard.adapters.protocol import build_system_prompt, parse_decision
from agentguard.errors import InvalidDecision
from agentguard.interfaces import AgentAdapter, LLMProvider
from agentguard.models import AgentContext, AgentSpec, Decision


class LLMAgentAdapter(AgentAdapter):
    def __init__(self, spec: AgentSpec, llm: LLMProvider):
        self.spec = spec
        self.llm = llm

    def system_prompt(self, tools: list[dict[str, Any]]) -> str:
        return build_system_prompt(self.spec.system_prompt, tools)

    async def decide(self, ctx: AgentContext) -> Decision:
        messages = [{"role": "system", "content": ctx.system_prompt}, *ctx.messages]
        response = await self.llm.complete(
            messages,
            model=self.spec.model,
            temperature=float(self.spec.config.get("temperature", 0.0)),
            max_tokens=int(self.spec.config.get("max_tokens", 1024)),
            metadata={"step": ctx.step, "run_id": ctx.run_id},
        )
        try:
            decision = parse_decision(response.text)
        except InvalidDecision as exc:
            exc.raw, exc.usage = response.text, response.usage  # keep tokens/raw for the trace
            raise
        decision.usage = response.usage
        decision.model = response.model or self.spec.model
        decision.provider = self.llm.name
        return decision
