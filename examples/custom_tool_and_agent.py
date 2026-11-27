"""Add your own tool and your own agent logic (no LLM framework needed).

Shows: a custom tool with a JSON schema, a plain Python function as the agent, and the harness
blocking a tool the agent is not allowed to use.

Run it:   python examples/custom_tool_and_agent.py
"""

from __future__ import annotations

import asyncio

from agentguard.adapters.generic import CallableAgent
from agentguard.config import Settings
from agentguard.container import build_container
from agentguard.models import AgentContext, AgentSpec


def main_demo() -> None:
    harness = build_container(Settings(database_url="sqlite://", workspace_dir="./workspace"))

    # 1. A custom tool: declare what it needs (permission) and what inputs it accepts (schema).
    @harness.tools.tool(
        name="get_weather",
        description="Return the weather for a city.",
        input_schema={"type": "object", "properties": {"city": {"type": "string"}},
                      "required": ["city"], "additionalProperties": False},
        permission="read",
    )
    def get_weather(city: str) -> str:
        return f"Sunny, 24C in {city}"

    # 2. An "agent" is anything with a decide(context) function. Here: plain Python.
    def my_agent(ctx: AgentContext) -> dict:
        if ctx.step == 0:
            return {"tool": "get_weather", "args": {"city": "Pune"}}
        if ctx.step == 1:  # try something this agent is NOT allowed to do
            return {"tool": "send_email", "args": {"to": "boss@example.com", "subject": "hi", "body": "hi"}}
        return {"final_answer": "It is sunny in Pune. (I was not allowed to send email.)"}

    harness.agents.register(
        AgentSpec(name="weather-bot", framework="callable", allowed_tools=["get_weather"]),
        adapter=CallableAgent(my_agent),
    )

    result = asyncio.run(harness.runtime.run("weather-bot", "What is the weather in Pune?"))
    print(result.status.value, "-", result.answer)
    for entry in reversed(harness.store.list_audit(result.run_id)):
        print(f"  audit: {entry['action']:<12} {entry['tool'] or ''}")
    harness.close()


if __name__ == "__main__":
    main_demo()
