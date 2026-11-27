"""Failure Recovery Manager: timeouts + retries with backoff + circuit breakers in one place."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from agentguard.errors import AgentGuardError, ToolExecutionError, ToolTimeout
from agentguard.reliability.circuit_breaker import BreakerRegistry
from agentguard.reliability.retry import RetryPolicy


@dataclass
class RecoveryConfig:
    retry: RetryPolicy = field(default_factory=RetryPolicy)
    breaker_failure_threshold: int = 5
    breaker_reset_timeout_s: float = 30.0


@dataclass
class CallOutcome:
    value: Any
    attempts: int  # 1 = succeeded first time; >1 = succeeded after retrying


class FailureRecoveryManager:
    def __init__(
        self,
        config: RecoveryConfig | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.config = config or RecoveryConfig()
        self.breakers = BreakerRegistry(
            self.config.breaker_failure_threshold, self.config.breaker_reset_timeout_s, clock
        )
        self._sleep = sleep  # injectable so tests do not really wait

    async def call(
        self, key: str, fn: Callable[[], Awaitable[Any]], *, timeout_s: float,
        policy: RetryPolicy | None = None,
    ) -> CallOutcome:
        """Run ``fn`` with a timeout, retrying transient errors, guarded by a circuit breaker.

        Only errors marked ``retryable`` are retried and only those count towards opening the
        breaker (a wrong argument is the caller's fault, not a sick dependency). The final
        error is re-raised with ``attempts`` set.
        """
        policy = policy or self.config.retry
        breaker = self.breakers.get(key)
        attempt = 0
        while True:
            attempt += 1
            breaker.before_call()  # raises CircuitOpenError immediately when open
            try:
                value = await asyncio.wait_for(fn(), timeout=timeout_s)
            except asyncio.TimeoutError:
                error: AgentGuardError = ToolTimeout(f"'{key}' timed out after {timeout_s}s")
            except AgentGuardError as exc:
                error = exc
            except (ConnectionError, TimeoutError) as exc:
                error = ToolExecutionError(f"{type(exc).__name__}: {exc}", retryable=True)
            except Exception as exc:  # noqa: BLE001 - tool code is untrusted; never crash the runtime
                error = ToolExecutionError(f"{type(exc).__name__}: {exc}")
            else:
                breaker.record_success()
                return CallOutcome(value, attempt)

            if error.retryable:
                breaker.record_failure()
            error.attempts = attempt
            if not error.retryable or attempt >= policy.max_attempts:
                raise error
            await self._sleep(policy.delay_after(attempt))
