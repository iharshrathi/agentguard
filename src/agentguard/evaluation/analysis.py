"""Per-run analysis: hallucination heuristics and plain-language failure explanations."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")

EXPLANATIONS = {
    "loop_detected": ("The agent kept repeating the same tool call(s).",
                      "Improve the prompt or tool descriptions so the agent knows when to stop; "
                      "check the tool output actually answers the question."),
    "repeated_failures": ("Several consecutive steps failed, so the harness stopped the run.",
                          "Look at the failed steps below: usually wrong arguments, a missing "
                          "permission or an unreliable tool."),
    "too_many_failures": ("The run accumulated too many failures overall.",
                          "Check which tool or decision type fails most; consider a stronger model."),
    "max_steps": ("The agent used all its steps without giving a final answer.",
                  "Raise max_steps only if the task really needs it; otherwise simplify the task."),
    "max_tool_calls": ("The agent hit the tool-call limit.", "Check for needless or repeated calls."),
    "max_duration": ("The run exceeded its time limit.", "Look for slow tools or LLM latency."),
    "max_tokens": ("The run exceeded its token budget.", "Shorten tool outputs or the system prompt."),
    "max_cost": ("The run exceeded its cost budget.", "Use a cheaper model or lower the step count."),
    "context_overflow": ("The task and system prompt do not fit in the context window.",
                         "Shorten the task/system prompt or raise max_context_tokens."),
    "cancelled": ("The run was cancelled by a user.", "It can be resumed from its checkpoint."),
    "circuit_open": ("The LLM provider's circuit breaker is open after repeated failures.",
                     "Check provider status/API key, then resume the run."),
    "llm_error": ("The LLM provider kept failing.",
                  "Check API keys, quotas and provider status, then resume."),
    "agent_not_available": ("The agent's code is not loaded in this process.",
                            "Re-register the agent from Python, then resume."),
}


def _numbers(text: str) -> set[str]:
    """All numbers in ``text`` in a canonical form (so '87', '87.0' and '+87' compare equal)."""
    found = set()
    for raw in _NUMBER.findall(text):
        value = float(raw)
        found.add(str(int(value)) if value.is_integer() else str(value))
    return found


def detect_hallucinations(task: str, steps: list[dict[str, Any]], answer: str | None) -> list[str]:
    """Heuristic flags (not proof): invented tools/arguments and numbers nobody produced.

    * invalid tool call: the agent called a tool that does not exist or with arguments that
      break the tool's schema.
    * ungrounded number: the final answer contains a number that is neither in the task nor in
      any tool output.
    """
    flags: list[str] = []
    for step in steps:
        data = step.get("data") or {}
        if step["type"] == "tool" and not step.get("ok") and data.get("error_kind") in (
            "unknown_tool", "invalid_input"
        ):
            flags.append(f"invalid tool call: {step.get('name')} ({data['error_kind']})")
    if answer:
        grounded = _numbers(task)
        for step in steps:
            if step["type"] == "tool" and step.get("ok"):
                grounded |= _numbers(str((step.get("data") or {}).get("output", "")))
        invented = sorted(_numbers(answer) - grounded)
        if invented:
            flags.append(f"ungrounded number(s) in answer: {', '.join(invented[:5])}")
    return flags


def analyze_run(run: dict[str, Any], steps: list[dict[str, Any]]) -> dict[str, Any]:
    # approvals and guardrails explain *why a run ended*; they are not failed work
    failed = [s for s in steps if s.get("ok") is False and s["type"] not in ("approval", "guardrail")]
    kinds = Counter(
        (s.get("data") or {}).get("error_kind") or s["name"] or s["type"] for s in failed
    )
    flags = detect_hallucinations(run["task"], steps, run.get("answer"))
    status, reason = run["status"], run.get("termination_reason")

    if status == "succeeded" and not failed:
        summary, suggestion = "The run succeeded without incidents.", None
    elif status == "succeeded":
        listing = ", ".join(f"{k} x{n}" for k, n in kinds.items())
        summary = (f"The run succeeded after {len(failed)} failed step(s) ({listing}); "
                   "the harness' feedback helped the agent recover.")
        suggestion = "Consider improving the prompt or tool descriptions to avoid these mistakes."
    elif status in ("running", "pending", "awaiting_approval"):
        summary, suggestion = f"The run is {status.replace('_', ' ')}.", None
    elif reason in EXPLANATIONS:
        summary, suggestion = EXPLANATIONS[reason]
    else:
        summary = run.get("error") or f"The run ended as {status}."
        suggestion = "Inspect the failed steps in the trace."
    return {
        "status": status,
        "termination_reason": reason,
        "summary": summary,
        "suggestion": suggestion,
        "error": run.get("error"),
        "failure_counts": dict(kinds),
        "failed_steps": [
            {"idx": s["idx"], "type": s["type"], "name": s["name"],
             "error": (s.get("data") or {}).get("error")}
            for s in failed
        ],
        "hallucination_flags": flags,
    }
