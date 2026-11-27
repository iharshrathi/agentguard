"""All exceptions raised on purpose by AgentGuard.

Every error carries a short machine-readable ``code`` and a ``retryable`` flag. The
reliability layer only retries errors whose ``retryable`` flag is True.
"""

from __future__ import annotations

from typing import Any


class AgentGuardError(Exception):
    """Base class for all AgentGuard errors."""

    code = "agentguard_error"
    retryable = False
    attempts = 1  # how many times the failing call was tried (set by the recovery manager)

    def __init__(self, message: str = "", *, retryable: bool | None = None):
        super().__init__(message)
        if retryable is not None:
            self.retryable = retryable


class AgentNotFound(AgentGuardError):
    code = "agent_not_found"


class AgentNotAvailable(AgentGuardError):
    """The agent is stored in the database but its code is not loaded in this process."""

    code = "agent_not_available"


class ToolNotFound(AgentGuardError):
    code = "tool_not_found"


class ToolValidationError(AgentGuardError):
    """Tool input or output does not match the tool's JSON schema."""

    code = "tool_validation_error"


class PermissionDenied(AgentGuardError):
    code = "permission_denied"


class ApprovalDenied(AgentGuardError):
    code = "approval_denied"


class ToolExecutionError(AgentGuardError):
    """A tool failed while running. Set ``retryable=True`` for transient failures."""

    code = "tool_execution_error"


class ToolTimeout(ToolExecutionError):
    code = "tool_timeout"
    retryable = True


class CircuitOpenError(AgentGuardError):
    """The circuit breaker for this dependency is open, so the call was not attempted."""

    code = "circuit_open"


class LLMError(AgentGuardError):
    code = "llm_error"


class InvalidDecision(AgentGuardError):
    """The agent returned something that is not a valid tool call or final answer."""

    code = "invalid_decision"
    raw: str = ""  # what the model actually said (kept for the trace)
    usage: Any = None  # token usage of that call, so it can still be billed


class OutputValidationError(AgentGuardError):
    code = "output_validation_error"


class ContextOverflow(AgentGuardError):
    code = "context_overflow"


class LoopDetected(AgentGuardError):
    code = "loop_detected"


class LimitExceeded(AgentGuardError):
    code = "limit_exceeded"


class ConfigurationError(AgentGuardError):
    """Missing or invalid configuration (for example a missing API key)."""

    code = "configuration_error"


class RunNotFound(AgentGuardError):
    code = "run_not_found"


class RunStateError(AgentGuardError):
    """The requested operation is not valid for the run's current state."""

    code = "run_state_error"
