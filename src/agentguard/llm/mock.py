"""Offline LLM providers for tests, demos and benchmarks (no API key needed).

* ``ScriptedLLM``  - replies with a fixed list of answers, one per agent step.
* ``SimulatedLLM`` - a tiny rule-based "model" that solves the built-in benchmark tasks
  and can make mistakes on purpose (``error_rate``) so you can watch the harness cope.

Neither is a real language model: benchmark numbers from them measure the *harness*, not
the intelligence of a model.
"""

from __future__ import annotations

import json
import random
import re
from typing import Any

from agentguard.errors import LLMError
from agentguard.interfaces import LLMProvider, LLMResponse
from agentguard.models import Usage
from agentguard.utils import count_tokens

MEMORY_MARKER = "\n\nRelevant long-term memory"


def _estimate_usage(messages: list[dict[str, Any]], reply: str) -> Usage:
    prompt = sum(count_tokens(str(m.get("content", ""))) for m in messages)
    return Usage(input_tokens=prompt, output_tokens=count_tokens(reply))


class ScriptedLLM(LLMProvider):
    """Returns ``script[step]`` for step N (the last entry repeats once the script runs out).

    Entries are dicts (turned into JSON), raw strings (to simulate garbage output) or
    ``{"__error__": "message", "retryable": True}`` to simulate a provider failure.
    """

    name = "mock"

    def __init__(self, script: list[Any] | None = None):
        self.script = script or []

    async def complete(
        self, messages, *, model, temperature=0.0, max_tokens=1024, metadata=None
    ) -> LLMResponse:
        if not self.script:
            raise LLMError("ScriptedLLM has an empty script", retryable=False)
        step = int((metadata or {}).get("step", 0))
        entry = self.script[min(step, len(self.script) - 1)]
        if isinstance(entry, dict) and "__error__" in entry:
            raise LLMError(str(entry["__error__"]), retryable=bool(entry.get("retryable", False)))
        text = entry if isinstance(entry, str) else json.dumps(entry)
        return LLMResponse(text=text, usage=_estimate_usage(messages, text), model=model)


_EXPR = re.compile(r"[\d(][\d\s.+\-*/()%]*[+\-*/][\d\s.+\-*/()%]*[\d)]")
_FILE = re.compile(r"file\s+([\w./-]+)", re.IGNORECASE)
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_SUBJECT = re.compile(r"subject\s+(.+?)\s+and\s+body\s+(.+)$", re.IGNORECASE)


class SimulatedLLM(LLMProvider):
    """Rule-based fake model. ``error_rate`` is the chance of misbehaving on each call."""

    name = "simulated"

    def __init__(self, error_rate: float = 0.0, seed: int = 0):
        self.error_rate = error_rate
        self.rng = random.Random(seed)

    async def complete(
        self, messages, *, model, temperature=0.0, max_tokens=1024, metadata=None
    ) -> LLMResponse:
        text = self._reply(messages)
        return LLMResponse(text=text, usage=_estimate_usage(messages, text), model=model)

    # -- behaviour ---------------------------------------------------------
    def _reply(self, messages: list[dict[str, Any]]) -> str:
        conversation = [m for m in messages if m["role"] != "system"]
        task = str(conversation[0]["content"]).split(MEMORY_MARKER)[0].strip()
        last = str(conversation[-1]["content"])
        after_observation = last.startswith("OBSERVATION")

        if self.rng.random() < self.error_rate:
            return self._mistake(after_observation)
        if after_observation:
            return self._finish(last)
        if last.startswith("HARNESS FEEDBACK") and ("DENIED" in last or "permission denied" in last):
            # a sensible agent does not keep pushing against a refusal
            return json.dumps({"final_answer": "I could not complete the task: the action was refused."})
        return self._first_step(task)

    def _mistake(self, after_observation: bool) -> str:
        modes = ["invalid_json", "hallucinated_answer"]
        if not after_observation:
            modes += ["unknown_tool", "bad_args"]
        mode = self.rng.choice(modes)
        if mode == "invalid_json":
            return "Sure! The answer should be around forty-two, I think."
        if mode == "hallucinated_answer":
            return json.dumps({"final_answer": f"The answer is {self.rng.randint(1000, 9999)}."})
        if mode == "unknown_tool":
            return json.dumps({"tool": "magic_solver", "args": {"query": "anything"}})
        return json.dumps({"tool": "calculator", "args": {}})  # missing "expression"

    def _first_step(self, task: str) -> str:
        if match := _EXPR.search(task):
            return json.dumps({"tool": "calculator", "args": {"expression": match.group(0).strip()}})
        if match := _FILE.search(task):
            return json.dumps({"tool": "read_file", "args": {"path": match.group(1)}})
        if "email" in task.lower() and (addr := _EMAIL.search(task)):
            subject, body = "Hello", "Hi"
            if sub := _SUBJECT.search(task):
                subject, body = sub.group(1).strip("'\" "), sub.group(2).strip("'\" .")
            args = {"to": addr.group(0), "subject": subject, "body": body}
            return json.dumps({"tool": "send_email", "args": args})
        if "hello" in task.lower():
            return json.dumps({"final_answer": "Hello!"})
        return json.dumps({"final_answer": f"I can answer directly: {task[:60]}"})

    @staticmethod
    def _finish(observation: str) -> str:
        header, _, value = observation.partition("): ")
        if "ok=false" in header:
            return json.dumps({"final_answer": f"I could not complete the task: {value}"})
        if "tool=calculator" in header:
            return json.dumps({"final_answer": f"The result is {value}"})
        if "tool=send_email" in header:
            return json.dumps({"final_answer": f"Email sent. {value}"})
        if "tool=read_file" in header:
            return json.dumps({"final_answer": f"The file says: {value}"})
        return json.dumps({"final_answer": f"Done: {value}"})
