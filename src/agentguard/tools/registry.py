"""Central tool registry: every tool an agent can use is declared (and validated) here."""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Callable
from typing import Any, Literal

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError, best_match
from pydantic import BaseModel, Field

from agentguard.errors import ToolNotFound, ToolValidationError


class ToolSpec(BaseModel):
    name: str = Field(pattern=r"^[A-Za-z0-9_]+$")
    description: str
    input_schema: dict[str, Any] = Field(default_factory=lambda: {"type": "object", "properties": {}})
    output_schema: dict[str, Any] | None = None
    permission: str = "read"  # checked against the agent's role (see security.manager)
    risk: Literal["low", "medium", "high"] = "low"
    requires_approval: bool = False  # a human must approve every call
    timeout_s: float = 10.0
    sandboxed: bool = False  # runs untrusted code in Docker


class Tool:
    """A tool = its spec + the Python function that does the work (sync or async)."""

    def __init__(self, spec: ToolSpec, handler: Callable[..., Any]):
        try:
            Draft202012Validator.check_schema(spec.input_schema)
            if spec.output_schema:
                Draft202012Validator.check_schema(spec.output_schema)
        except SchemaError as exc:
            raise ValueError(f"Tool '{spec.name}' has an invalid JSON schema: {exc.message}") from exc
        self.spec = spec
        self.handler = handler
        self._input_validator = Draft202012Validator(spec.input_schema)
        self._output_validator = Draft202012Validator(spec.output_schema) if spec.output_schema else None

    @property
    def name(self) -> str:
        return self.spec.name

    def validate_input(self, args: Any) -> None:
        if not isinstance(args, dict):
            raise ToolValidationError(f"Arguments for '{self.name}' must be a JSON object")
        error = best_match(self._input_validator.iter_errors(args))
        if error is not None:
            where = ".".join(str(p) for p in error.absolute_path) or "(root)"
            raise ToolValidationError(f"Invalid arguments for '{self.name}' at {where}: {error.message}")

    def validate_output(self, output: Any) -> None:
        if self._output_validator is None:
            return
        error = best_match(self._output_validator.iter_errors(output))
        if error is not None:
            raise ToolValidationError(f"Tool '{self.name}' returned invalid output: {error.message}")

    async def run(self, args: dict[str, Any]) -> Any:
        """Call the handler. Sync handlers run in a worker thread so they cannot block the loop."""
        if inspect.iscoroutinefunction(self.handler):
            return await self.handler(**args)
        return await asyncio.to_thread(self.handler, **args)


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> Tool:
        if tool.name in self._tools:
            raise ValueError(f"Tool '{tool.name}' is already registered")
        self._tools[tool.name] = tool
        return tool

    def tool(self, **spec_fields: Any) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """Decorator: ``@registry.tool(name="x", description="...", input_schema={...})``."""

        def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
            self.register(Tool(ToolSpec(**spec_fields), func))
            return func

        return decorator

    def get(self, name: str) -> Tool:
        try:
            return self._tools[name]
        except KeyError:
            raise ToolNotFound(f"Unknown tool '{name}'") from None

    def has(self, name: str) -> bool:
        return name in self._tools

    def names(self) -> list[str]:
        return sorted(self._tools)

    def specs(self, names: list[str] | None = None) -> list[dict[str, Any]]:
        """Tool descriptions as shown to the agent (only the allowed ones)."""
        selected = self.names() if names is None or "*" in names else [n for n in names if n in self._tools]
        return [self._tools[n].spec.model_dump(mode="json") for n in sorted(selected)]
