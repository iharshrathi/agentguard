"""Plug a LangGraph graph into the harness.

The graph only decides the NEXT step; the harness executes the tools and enforces permissions,
limits, retries and approvals. Requires:  pip install langgraph

Run it:   python examples/langgraph_agent.py
"""

from __future__ import annotations

import asyncio
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from agentguard.adapters.generic import LangGraphAdapter
from agentguard.config import Settings
from agentguard.container import build_container
from agentguard.models import AgentSpec


class State(TypedDict, total=False):
    # keys the harness passes in
    task: str
    messages: list
    tools: list
    memories: list
    step: int
    # key your graph must set
    decision: dict[str, Any]


def plan(state: State) -> State:
    """Replace this node with real LangGraph logic (LLM calls, routing, sub-graphs...)."""
    if state["step"] == 0:
        return {"decision": {"tool": "calculator", "args": {"expression": "6 * 7"}}}
    last_observation = state["messages"][-1]["content"]  # e.g. "OBSERVATION (tool=calculator, ok=true): 42"
    return {"decision": {"final_answer": f"The answer is {last_observation.rsplit(': ', 1)[-1]}"}}


def build_graph():
    builder = StateGraph(State)
    builder.add_node("plan", plan)
    builder.add_edge(START, "plan")
    builder.add_edge("plan", END)
    return builder.compile()


async def main() -> None:
    harness = build_container(Settings(database_url="sqlite://", workspace_dir="./workspace"))
    harness.agents.register(
        AgentSpec(name="graph-agent", framework="langgraph", allowed_tools=["calculator"]),
        adapter=LangGraphAdapter(build_graph()),
    )
    result = await harness.runtime.run("graph-agent", "What is 6 * 7?")
    print(result.status.value, "-", result.answer)
    harness.close()


if __name__ == "__main__":
    asyncio.run(main())
