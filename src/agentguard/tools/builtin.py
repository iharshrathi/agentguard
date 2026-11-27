"""A few ready-made tools. They double as examples of how to write your own."""

from __future__ import annotations

import ast
import operator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentguard.errors import ToolExecutionError
from agentguard.tools.registry import Tool, ToolRegistry, ToolSpec
from agentguard.tools.sandbox import DockerSandbox

MAX_READ_CHARS = 20_000

_BINARY_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def safe_eval(expression: str) -> float | int:
    """Evaluate arithmetic only (no names, calls or attributes), so it cannot run code."""
    if len(expression) > 200:
        raise ToolExecutionError("Expression is too long")
    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except SyntaxError as exc:
        raise ToolExecutionError(f"Not a valid arithmetic expression: {exc.msg}") from exc

    def walk(node: ast.AST) -> float | int:
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
            left, right = walk(node.left), walk(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ToolExecutionError("Exponent too large")
            try:
                return _BINARY_OPS[type(node.op)](left, right)
            except ZeroDivisionError:
                raise ToolExecutionError("Division by zero") from None
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return _UNARY_OPS[type(node.op)](walk(node.operand))
        raise ToolExecutionError("Only numbers and + - * / // % ** ( ) are allowed")

    return walk(tree)


@dataclass
class Outbox:
    """Where the demo ``send_email`` tool 'sends' mail. No real email is ever sent."""

    sent: list[dict[str, Any]] = field(default_factory=list)


def _resolve_in_workspace(workspace: Path, relative: str) -> Path:
    root = workspace.resolve()
    target = (root / relative).resolve()
    if not target.is_relative_to(root):
        raise ToolExecutionError("Path escapes the workspace directory")
    return target


def register_builtin_tools(
    registry: ToolRegistry,
    workspace: Path,
    sandbox: DockerSandbox | None = None,
    outbox: Outbox | None = None,
) -> Outbox:
    """Register the standard tools. Returns the outbox so tests can inspect 'sent' mail."""
    workspace.mkdir(parents=True, exist_ok=True)
    outbox = outbox if outbox is not None else Outbox()
    sandbox = sandbox or DockerSandbox()

    def calculator(expression: str) -> str:
        value = safe_eval(expression)
        return str(int(value)) if isinstance(value, float) and value.is_integer() else str(value)

    def read_file(path: str) -> str:
        target = _resolve_in_workspace(workspace, path)
        if not target.is_file():
            raise ToolExecutionError(f"File not found: {path}")
        return target.read_text(encoding="utf-8", errors="replace")[:MAX_READ_CHARS]

    def write_file(path: str, content: str) -> str:
        target = _resolve_in_workspace(workspace, path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} characters to {path}"

    def send_email(to: str, subject: str, body: str) -> str:
        outbox.sent.append({"to": to, "subject": subject, "body": body})
        return f"Message queued for {to}"

    async def run_python(code: str) -> str:
        result = await sandbox.run_python(code, timeout_s=10.0)
        if result.exit_code != 0:
            raise ToolExecutionError(f"Code failed (exit {result.exit_code}): {result.stderr.strip()[-500:]}")
        return result.stdout

    def obj(properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
        return {"type": "object", "properties": properties, "required": required,
                "additionalProperties": False}

    string = {"type": "string"}
    tools = [
        (ToolSpec(
            name="calculator", description="Evaluate an arithmetic expression such as '12 * 7 + 3'.",
            input_schema=obj({"expression": {"type": "string", "minLength": 1}}, ["expression"]),
            output_schema={"type": "string"}, permission="read",
        ), calculator),
        (ToolSpec(
            name="read_file", description="Read a text file from the agent workspace.",
            input_schema=obj({"path": {"type": "string", "minLength": 1}}, ["path"]),
            output_schema={"type": "string"}, permission="read",
        ), read_file),
        (ToolSpec(
            name="write_file", description="Create or overwrite a text file in the workspace.",
            input_schema=obj({"path": {"type": "string", "minLength": 1}, "content": string},
                             ["path", "content"]),
            permission="write", risk="medium", requires_approval=True,
        ), write_file),
        (ToolSpec(
            name="send_email", description="Send an email (demo: stored in an outbox, never sent).",
            input_schema=obj({"to": {"type": "string", "pattern": r"^[^@\s]+@[^@\s]+\.[^@\s]+$"},
                              "subject": string, "body": string}, ["to", "subject", "body"]),
            permission="notify", risk="high", requires_approval=True,
        ), send_email),
        (ToolSpec(
            name="run_python", description="Run Python code in an isolated Docker sandbox; returns stdout.",
            input_schema=obj({"code": {"type": "string", "minLength": 1, "maxLength": 5000}}, ["code"]),
            output_schema={"type": "string"}, permission="execute", risk="high", sandboxed=True,
            timeout_s=30.0,
        ), run_python),
    ]
    for spec, handler in tools:
        registry.register(Tool(spec, handler))
    return outbox
