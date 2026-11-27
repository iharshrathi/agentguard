"""The JSON 'language' the native agent speaks, and a tolerant parser for it."""

from __future__ import annotations

import json
import re
from typing import Any

from agentguard.errors import InvalidDecision
from agentguard.models import Decision, ToolCallRequest

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)

PROTOCOL_INSTRUCTIONS = """\
You are an agent running inside a controlled harness.
Reply on every turn with ONE JSON object and nothing else.

To use a tool:   {"thought": "why", "tool": "<tool name>", "args": {<arguments>}}
To finish:       {"thought": "why", "final_answer": "<your answer>"}

Rules: use only the tools listed below; arguments must follow each tool's schema; never invent results.
Messages starting with "OBSERVATION" are real tool results. Messages starting with "HARNESS FEEDBACK"
explain what you did wrong - fix it. Finish as soon as you can answer."""


def build_system_prompt(agent_prompt: str, tools: list[dict[str, Any]]) -> str:
    lines = [agent_prompt.strip(), "", PROTOCOL_INSTRUCTIONS, "", "Available tools:"]
    if not tools:
        lines.append("(none - answer directly)")
    for tool in tools:
        schema = json.dumps(tool["input_schema"])
        lines.append(f"- {tool['name']}: {tool['description']} Input schema: {schema}")
    return "\n".join(lines)


def _extract_json(text: str) -> dict[str, Any]:
    candidates = [text.strip()]
    candidates += [m.strip() for m in _FENCE.findall(text)]
    start, end = text.find("{"), text.rfind("}")
    if 0 <= start < end:
        candidates.append(text[start : end + 1])
    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(value, dict):
            return value
    raise InvalidDecision("The reply is not a valid JSON object")


def parse_decision(raw: str | dict[str, Any]) -> Decision:
    """Turn model output into a ``Decision`` or raise ``InvalidDecision`` with a clear reason."""
    data = dict(raw) if isinstance(raw, dict) else _extract_json(raw)
    if isinstance(data.get("action"), dict):  # tolerate {"action": {"tool": ..., "args": ...}}
        data = {**data, **data["action"]}
    raw_text = raw if isinstance(raw, str) else json.dumps(raw)

    has_final = data.get("final_answer") is not None
    has_tool = data.get("tool") is not None
    if has_final == has_tool:
        raise InvalidDecision("Reply must contain exactly one of 'tool' or 'final_answer'")

    thought = str(data.get("thought", ""))
    if has_final:
        answer = data["final_answer"]
        return Decision(
            final_answer=answer if isinstance(answer, str) else json.dumps(answer),
            thought=thought, raw=raw_text,
        )
    tool, args = data["tool"], data.get("args", {})
    if not isinstance(tool, str) or not tool.strip():
        raise InvalidDecision("'tool' must be a non-empty string")
    if not isinstance(args, dict):
        raise InvalidDecision("'args' must be a JSON object")
    return Decision(tool_call=ToolCallRequest(tool=tool.strip(), args=args), thought=thought, raw=raw_text)
