"""Context Manager: fit the conversation into the model's token budget.

What it does, in order:
1. Always keeps the system prompt and the original task (raises ``ContextOverflow`` if even
   those do not fit).
2. Adds recalled long-term memories if there is room.
3. Shortens very long tool outputs and replaces repeated identical results by the newest one
   (so outdated duplicates never reach the model).
4. Keeps the most recent messages that fit and tells the model that older ones were dropped.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from agentguard.errors import ContextOverflow
from agentguard.utils import count_tokens, truncate

NOTE_RESERVE_TOKENS = 40


@dataclass
class ContextResult:
    messages: list[dict[str, str]]
    tokens: int
    dropped: int = 0
    truncated: int = 0
    memories_used: list[str] = field(default_factory=list)


class ContextManager:
    def __init__(
        self,
        max_context_tokens: int = 8000,
        reserve_output_tokens: int = 1024,
        memory_fraction: float = 0.2,
        max_message_tokens: int = 1000,
    ):
        self.max_context_tokens = max_context_tokens
        self.reserve_output_tokens = reserve_output_tokens
        self.memory_fraction = memory_fraction
        self.max_message_tokens = max_message_tokens

    def build(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        memories: list[str],
        max_context_tokens: int | None = None,
    ) -> ContextResult:
        """``messages[0]`` must be the task; the rest is the history, oldest first."""
        limit = max_context_tokens or self.max_context_tokens
        budget = limit - min(self.reserve_output_tokens, limit // 4)
        task = str(messages[0]["content"])
        base = count_tokens(system_prompt) + count_tokens(task) + NOTE_RESERVE_TOKENS
        if base > budget:
            raise ContextOverflow(
                f"System prompt + task need ~{base} tokens but only {budget} are available"
            )

        allowance = min(int(budget * self.memory_fraction), budget - base)
        memory_block, used = self._memory_block(memories, allowance)
        task_text = task + memory_block
        remaining = budget - base - count_tokens(memory_block)

        history, truncated = self._prepare_history(messages[1:])
        kept: list[dict[str, str]] = []
        for message in reversed(history):
            cost = count_tokens(message["content"])
            if cost > remaining:
                break
            kept.append(message)
            remaining -= cost
        kept.reverse()

        if history and not kept:  # even the newest message is too big: squeeze it
            newest = history[-1]
            if remaining < 20:
                raise ContextOverflow("No room left for the latest message in the context window")
            kept = [{"role": newest["role"], "content": truncate(newest["content"], remaining * 4)}]
            truncated += 1

        dropped = len(history) - len(kept)
        if dropped:
            tools = sorted({m["tool"] for m in messages[1:] if m.get("tool")})
            note = f"\n\n[Context note: {dropped} earlier message(s) were omitted to fit the context window."
            if tools:
                note += f" Tools used earlier: {', '.join(tools)}."
            task_text += note + "]"

        final = [{"role": "user", "content": task_text}, *kept]
        total = count_tokens(system_prompt) + sum(count_tokens(m["content"]) for m in final)
        return ContextResult(final, total, dropped, truncated, used)

    def _memory_block(self, memories: list[str], allowance: int) -> tuple[str, list[str]]:
        if not memories or allowance <= 10:
            return "", []
        lines: list[str] = []
        used: list[str] = []
        spent = count_tokens("\n\nRelevant long-term memory (may be outdated; verify with tools):")
        for memory in memories:
            cost = count_tokens(memory) + 2
            if spent + cost > allowance:
                break
            lines.append(f"- {memory}")
            used.append(memory)
            spent += cost
        if not lines:
            return "", []
        header = "\n\nRelevant long-term memory (may be outdated; verify with tools):\n"
        return header + "\n".join(lines), used

    def _prepare_history(self, messages: list[dict[str, Any]]) -> tuple[list[dict[str, str]], int]:
        """Shorten long messages and blank out superseded duplicate observations."""
        latest_by_sig: dict[str, int] = {}
        for index, message in enumerate(messages):
            if message.get("kind") == "observation" and message.get("sig"):
                latest_by_sig[message["sig"]] = index
        prepared: list[dict[str, str]] = []
        truncated = 0
        max_chars = self.max_message_tokens * 4
        for index, message in enumerate(messages):
            content = str(message["content"])
            sig = message.get("sig")
            if message.get("kind") == "observation" and sig and latest_by_sig.get(sig) != index:
                content = "OBSERVATION: [older identical result omitted; see the latest one]"
            elif len(content) > max_chars:
                content = truncate(content, max_chars)
                truncated += 1
            prepared.append({"role": message["role"], "content": content})
        return prepared, truncated
