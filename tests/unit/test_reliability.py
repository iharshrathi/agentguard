from __future__ import annotations

import asyncio

import pytest

from agentguard.errors import CircuitOpenError, ToolExecutionError, ToolTimeout
from agentguard.reliability.circuit_breaker import CircuitBreaker
from agentguard.reliability.manager import FailureRecoveryManager, RecoveryConfig
from agentguard.reliability.retry import RetryPolicy
from agentguard.runtime.loop import detect_loop


class TestRetryPolicy:
    def test_exponential_backoff_with_cap(self):
        policy = RetryPolicy(base_delay_s=1.0, factor=2.0, max_delay_s=5.0, jitter=0.0)
        assert [policy.delay_after(n) for n in (1, 2, 3, 4)] == [1.0, 2.0, 4.0, 5.0]

    def test_jitter_stays_in_range(self):
        policy = RetryPolicy(base_delay_s=10.0, max_delay_s=100.0, jitter=0.2)
        assert all(8.0 <= policy.delay_after(1) <= 12.0 for _ in range(50))


class Flaky:
    """Fails ``failures`` times (retryable) and then succeeds."""

    def __init__(self, failures: int, retryable: bool = True):
        self.failures, self.retryable, self.calls = failures, retryable, 0

    async def __call__(self):
        self.calls += 1
        if self.calls <= self.failures:
            raise ToolExecutionError("boom", retryable=self.retryable)
        return "ok"


@pytest.fixture
def manager():
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    config = RecoveryConfig(retry=RetryPolicy(max_attempts=3, base_delay_s=1.0, jitter=0.0))
    m = FailureRecoveryManager(config, sleep=fake_sleep)
    m.sleeps = sleeps
    return m


class TestRecoveryManager:
    async def test_retries_transient_errors_with_backoff(self, manager):
        fn = Flaky(failures=2)
        outcome = await manager.call("t", fn, timeout_s=1)
        assert outcome.value == "ok" and outcome.attempts == 3
        assert manager.sleeps == [1.0, 2.0]

    async def test_gives_up_after_max_attempts(self, manager):
        fn = Flaky(failures=10)
        with pytest.raises(ToolExecutionError) as info:
            await manager.call("t", fn, timeout_s=1)
        assert fn.calls == 3 and info.value.attempts == 3

    async def test_non_retryable_error_is_not_retried(self, manager):
        fn = Flaky(failures=10, retryable=False)
        with pytest.raises(ToolExecutionError):
            await manager.call("t", fn, timeout_s=1)
        assert fn.calls == 1

    async def test_timeout_becomes_retryable_tool_timeout(self, manager):
        calls = 0

        async def slow():
            nonlocal calls
            calls += 1
            await asyncio.sleep(1)

        with pytest.raises(ToolTimeout):
            await manager.call("t", slow, timeout_s=0.01)
        assert calls == 3

    async def test_unexpected_exceptions_are_wrapped_not_retried(self, manager):
        async def buggy():
            raise KeyError("oops")

        with pytest.raises(ToolExecutionError, match="KeyError") as info:
            await manager.call("t", buggy, timeout_s=1)
        assert info.value.attempts == 1

    async def test_connection_errors_are_retried(self, manager):
        calls = 0

        async def net():
            nonlocal calls
            calls += 1
            if calls < 2:
                raise ConnectionError("reset")
            return "ok"

        assert (await manager.call("t", net, timeout_s=1)).attempts == 2

    async def test_circuit_opens_after_repeated_transient_failures(self):
        config = RecoveryConfig(retry=RetryPolicy(max_attempts=1, base_delay_s=0),
                                breaker_failure_threshold=3)
        manager = FailureRecoveryManager(config)
        for _ in range(3):
            with pytest.raises(ToolExecutionError):
                await manager.call("svc", Flaky(failures=99), timeout_s=1)
        probe = Flaky(failures=0)
        with pytest.raises(CircuitOpenError):
            await manager.call("svc", probe, timeout_s=1)
        assert probe.calls == 0  # the call was never attempted
        assert manager.breakers.states() == {"svc": "open"}

    async def test_non_retryable_failures_do_not_trip_breaker(self):
        config = RecoveryConfig(retry=RetryPolicy(max_attempts=1), breaker_failure_threshold=2)
        manager = FailureRecoveryManager(config)
        for _ in range(5):
            with pytest.raises(ToolExecutionError):
                await manager.call("svc", Flaky(failures=99, retryable=False), timeout_s=1)
        assert (await manager.call("svc", Flaky(failures=0), timeout_s=1)).value == "ok"


class TestCircuitBreaker:
    def test_state_machine(self):
        now = [0.0]
        breaker = CircuitBreaker("x", failure_threshold=2, reset_timeout_s=10, clock=lambda: now[0])
        assert breaker.state == "closed"
        breaker.record_failure()
        breaker.record_failure()
        assert breaker.state == "open"
        with pytest.raises(CircuitOpenError):
            breaker.before_call()
        now[0] = 11.0
        assert breaker.state == "half_open"
        breaker.before_call()  # one probe is allowed
        with pytest.raises(CircuitOpenError):
            breaker.before_call()  # but only one
        breaker.record_failure()  # probe failed -> open again
        assert breaker.state == "open"
        now[0] = 22.0
        breaker.before_call()
        breaker.record_success()
        assert breaker.state == "closed"


class TestLoopDetection:
    def test_no_loop(self):
        assert detect_loop(["a", "b", "c"], 3) is None

    def test_same_call_repeated(self):
        assert "repeated 3 times" in detect_loop(["x", "a", "a", "a"], 3)

    def test_two_call_cycle(self):
        assert "cycle of 2" in detect_loop(["a", "b", "a", "b", "a", "b"], 3)

    def test_threshold_respected(self):
        assert detect_loop(["a", "a"], 3) is None
        assert detect_loop(["a", "a"], 2) is not None

    def test_progress_is_not_a_loop(self):
        assert detect_loop(["a", "a", "b", "a", "a", "b"], 3) is None
