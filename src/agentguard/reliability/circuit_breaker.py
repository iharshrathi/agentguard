"""Circuit breaker: stop hammering a dependency that keeps failing."""

from __future__ import annotations

import time
from collections.abc import Callable

from agentguard.errors import CircuitOpenError


class CircuitBreaker:
    """closed -> (N failures) -> open -> (after reset timeout) -> half_open -> closed/open.

    While open, calls fail immediately. In half_open one probe call is allowed: if it
    succeeds the breaker closes, if it fails the breaker opens again.
    """

    def __init__(
        self, name: str, failure_threshold: int = 5, reset_timeout_s: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.name = name
        self.failure_threshold = failure_threshold
        self.reset_timeout_s = reset_timeout_s
        self._clock = clock
        self._failures = 0
        self._opened_at: float | None = None
        self._probing = False

    @property
    def state(self) -> str:
        if self._opened_at is None:
            return "closed"
        if self._clock() - self._opened_at >= self.reset_timeout_s:
            return "half_open"
        return "open"

    def before_call(self) -> None:
        state = self.state
        if state == "open":
            raise CircuitOpenError(f"Circuit breaker for '{self.name}' is open; call skipped")
        if state == "half_open":
            if self._probing:
                raise CircuitOpenError(f"Circuit breaker for '{self.name}' is testing recovery")
            self._probing = True

    def record_success(self) -> None:
        self._failures = 0
        self._opened_at = None
        self._probing = False

    def record_failure(self) -> None:
        self._failures += 1
        if self._probing or self._failures >= self.failure_threshold:
            self._opened_at = self._clock()
        self._probing = False


class BreakerRegistry:
    def __init__(
        self, failure_threshold: int = 5, reset_timeout_s: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._breakers: dict[str, CircuitBreaker] = {}
        self._threshold = failure_threshold
        self._reset = reset_timeout_s
        self._clock = clock

    def get(self, name: str) -> CircuitBreaker:
        if name not in self._breakers:
            self._breakers[name] = CircuitBreaker(name, self._threshold, self._reset, self._clock)
        return self._breakers[name]

    def states(self) -> dict[str, str]:
        return {name: b.state for name, b in self._breakers.items()}
