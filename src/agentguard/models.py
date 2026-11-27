"""Plain data models shared by every module (the 'vocabulary' of the harness)."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class RunStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    AWAITING_APPROVAL = "awaiting_approval"
    SUCCEEDED = "succeeded"
    FAILED = "failed"  # something broke (e.g. LLM down, context overflow)
    TERMINATED = "terminated"  # a guardrail stopped the run (loop, limit, repeated failures)
    INTERRUPTED = "interrupted"  # the process died mid-run; can be resumed from a checkpoint


TERMINAL_STATUSES = {
    RunStatus.SUCCEEDED,
    RunStatus.FAILED,
    RunStatus.TERMINATED,
}


class RunLimits(BaseModel):
    """Hard limits the runtime enforces for a single run."""

    max_steps: int = 15
    max_tool_calls: int = 20
    max_duration_s: float = 120.0
    max_total_tokens: int = 50_000
    max_cost_usd: float = 1.0
    max_consecutive_failures: int = 3
    max_total_failures: int = 8
    loop_repeat_threshold: int = 3  # same call (or call cycle) this many times => loop
    max_context_tokens: int = 8_000
    llm_timeout_s: float = 60.0


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total(self) -> int:
        return self.input_tokens + self.output_tokens


class ToolCallRequest(BaseModel):
    tool: str
    args: dict[str, Any] = Field(default_factory=dict)


class Decision(BaseModel):
    """What an agent wants to do next: call a tool OR give the final answer."""

    tool_call: ToolCallRequest | None = None
    final_answer: str | None = None
    thought: str = ""
    raw: str = ""
    usage: Usage = Field(default_factory=Usage)
    model: str = ""
    provider: str = ""

    @property
    def is_final(self) -> bool:
        return self.final_answer is not None


class AgentSpec(BaseModel):
    """Registration record for an agent."""

    name: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_.-]+$")
    description: str = ""
    framework: str = "native"  # native | callable | langgraph | <your own>
    provider: str = "mock"  # openai | gemini | mock | simulated
    model: str = "mock-model"
    system_prompt: str = "You are a careful assistant that uses tools when needed."
    role: str = "reader"  # RBAC role, see security.manager.DEFAULT_ROLES
    allowed_tools: list[str] = Field(default_factory=list)
    limits: RunLimits = Field(default_factory=RunLimits)
    config: dict[str, Any] = Field(default_factory=dict)


class AgentContext(BaseModel):
    """Everything the harness hands to an agent when asking for its next decision."""

    run_id: str
    agent_name: str
    task: str
    step: int  # how many decisions have been requested so far in this run
    system_prompt: str = ""
    messages: list[dict[str, Any]] = Field(default_factory=list)  # budgeted conversation
    tools: list[dict[str, Any]] = Field(default_factory=list)  # tools this agent may use
    memories: list[str] = Field(default_factory=list)


class RunResult(BaseModel):
    run_id: str
    agent: str
    status: RunStatus
    answer: str | None = None
    error: str | None = None
    termination_reason: str | None = None
    steps: int = 0
    tool_calls: int = 0
    failures: int = 0
    recovered: bool = False
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    duration_s: float = 0.0
