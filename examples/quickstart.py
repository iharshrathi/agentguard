"""Quickstart: run an agent inside the harness and look at what the harness did.

Run it:   python examples/quickstart.py
No API key needed - it uses the built-in scripted "mock" LLM.
"""

from __future__ import annotations

import asyncio

from agentguard.config import Settings
from agentguard.container import build_container
from agentguard.models import AgentSpec

# What the fake LLM will "say" on each step. Step 0 tries a tool that does not exist (a
# hallucination), step 1 uses the calculator correctly, step 2 gives the final answer.
SCRIPT = [
    {"thought": "I will ask my magic solver", "tool": "magic_solver", "args": {"q": "12*7+3"}},
    {"thought": "That failed, use the calculator", "tool": "calculator",
     "args": {"expression": "12 * 7 + 3"}},
    {"thought": "I have the result", "final_answer": "12 * 7 + 3 = 87"},
]


async def main() -> None:
    # The container wires every module together (database, tools, security, memory, runtime...).
    harness = build_container(Settings(database_url="sqlite://", workspace_dir="./workspace"))

    harness.agents.register(AgentSpec(
        name="calc-agent",
        provider="mock",                      # offline scripted model
        config={"script": SCRIPT},
        allowed_tools=["calculator"],         # the ONLY tool this agent may use
    ))

    result = await harness.runtime.run("calc-agent", "What is 12 * 7 + 3?")

    print(f"status : {result.status.value}")
    print(f"answer : {result.answer}")
    print(f"failures the harness caught and fed back to the agent: {result.failures}")
    print(f"tokens : {result.input_tokens + result.output_tokens}   cost: ${result.cost_usd:.6f}")
    print("\nExecution trace:")
    for step in harness.store.list_steps(result.run_id):
        status = "ok " if step["ok"] else "ERR"
        detail = step["data"].get("error") or step["data"].get("output") or step["data"].get("tool") or ""
        print(f"  #{step['idx']} {step['type']:<9} {status} {step['name'] or '':<14} {detail}")

    harness.close()


if __name__ == "__main__":
    asyncio.run(main())
