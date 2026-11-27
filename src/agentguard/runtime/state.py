"""The mutable state of one run. It is what gets checkpointed and resumed."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class RunState(BaseModel):
    run_id: str
    agent: str
    task: str
    messages: list[dict[str, Any]] = Field(default_factory=list)  # task first, then history
    memories: list[str] = Field(default_factory=list)
    memories_loaded: bool = False
    step: int = 0  # decisions requested so far
    tool_calls: int = 0
    failures: int = 0
    consecutive_failures: int = 0
    retries: int = 0  # extra attempts spent on transient errors
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    elapsed_s: float = 0.0
    approval_wait_s: float = 0.0  # time spent waiting for humans is not counted against the limit
    call_history: list[str] = Field(default_factory=list)
    answer: str | None = None
    auto_approve: bool | None = None  # benchmarks only: decide approvals automatically
