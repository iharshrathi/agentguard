"""Output validation: a task is only 'successful' if the final answer passes these checks."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import best_match

from agentguard.errors import OutputValidationError
from agentguard.models import AgentSpec

# A custom check returns an error message, or None when the answer is fine.
CustomValidator = Callable[[str, AgentSpec], str | None]


class OutputValidator:
    """Rules come from ``agent.config["output"]``:

    ``min_length``, ``max_length``, ``must_contain`` (list), ``must_not_contain`` (list),
    ``regex`` (answer must match) and ``json_schema`` (answer must be JSON matching it).
    Python callbacks can be added with ``add_check``.
    """

    def __init__(self) -> None:
        self._custom: list[CustomValidator] = []

    def add_check(self, check: CustomValidator) -> None:
        self._custom.append(check)

    def validate(self, agent: AgentSpec, answer: str | None) -> None:
        if answer is None or not answer.strip():
            raise OutputValidationError("The final answer is empty")
        rules: dict[str, Any] = agent.config.get("output", {})
        if len(answer) < rules.get("min_length", 1):
            raise OutputValidationError(f"The answer is shorter than {rules['min_length']} characters")
        if "max_length" in rules and len(answer) > rules["max_length"]:
            raise OutputValidationError(f"The answer is longer than {rules['max_length']} characters")
        lowered = answer.lower()
        for needle in rules.get("must_contain", []):
            if needle.lower() not in lowered:
                raise OutputValidationError(f"The answer must mention '{needle}'")
        for needle in rules.get("must_not_contain", []):
            if needle.lower() in lowered:
                raise OutputValidationError(f"The answer must not contain '{needle}'")
        if "regex" in rules and not re.search(rules["regex"], answer):
            raise OutputValidationError("The answer does not match the required format")
        if "json_schema" in rules:
            try:
                payload = json.loads(answer)
            except ValueError as exc:
                raise OutputValidationError("The answer must be valid JSON") from exc
            error = best_match(Draft202012Validator(rules["json_schema"]).iter_errors(payload))
            if error is not None:
                raise OutputValidationError(f"The JSON answer is invalid: {error.message}")
        for check in self._custom:
            message = check(answer, agent)
            if message:
                raise OutputValidationError(message)
