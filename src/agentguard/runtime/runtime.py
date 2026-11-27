"""Execution Runtime: the control loop that sits between an agent and the outside world.

The agent only ever *proposes* the next step. This loop is what actually enforces things:

    limits -> build context -> ask agent -> (loop check) -> tool lookup -> permission check
    -> input validation -> human approval -> execute (timeout/retry/breaker) -> output
    validation -> record trace -> checkpoint -> repeat

Every guardrail turns a problem into either (a) feedback the agent can learn from, or
(b) a clean, explained stop of the run.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass
from typing import Any

from agentguard.agents.registry import AgentRegistry
from agentguard.context.manager import ContextManager
from agentguard.errors import (
    AgentGuardError,
    AgentNotAvailable,
    ContextOverflow,
    InvalidDecision,
    OutputValidationError,
    PermissionDenied,
    RunNotFound,
    RunStateError,
    ToolNotFound,
    ToolValidationError,
)
from agentguard.llm.pricing import estimate_cost
from agentguard.memory.manager import MemoryManager
from agentguard.models import (
    AgentContext,
    AgentSpec,
    Decision,
    RunLimits,
    RunResult,
    RunStatus,
    Usage,
)
from agentguard.observability.tracing import Observability
from agentguard.reliability.checkpoint import CheckpointManager
from agentguard.reliability.manager import FailureRecoveryManager
from agentguard.reliability.validation import OutputValidator
from agentguard.runtime.loop import detect_loop
from agentguard.runtime.state import RunState
from agentguard.security.manager import SecurityManager
from agentguard.storage.store import Store
from agentguard.tools.registry import ToolRegistry
from agentguard.utils import canonical_json, new_id, truncate

log = logging.getLogger(__name__)

MAX_RECORDED_CHARS = 2000  # long tool outputs are shortened in the trace


@dataclass
class Outcome:
    """How a run ended."""

    status: RunStatus
    reason: str | None = None
    message: str | None = None


class ExecutionRuntime:
    def __init__(
        self,
        *,
        store: Store,
        agents: AgentRegistry,
        tools: ToolRegistry,
        security: SecurityManager,
        memory: MemoryManager,
        context: ContextManager,
        recovery: FailureRecoveryManager,
        observability: Observability,
        validator: OutputValidator,
    ):
        self.store = store
        self.agents = agents
        self.tools = tools
        self.security = security
        self.memory = memory
        self.context = context
        self.recovery = recovery
        self.obs = observability
        self.validator = validator
        self.checkpoints = CheckpointManager(store)
        self._tasks: dict[str, asyncio.Task[RunResult]] = {}

    # ------------------------------------------------------------------ public API
    async def run(
        self, agent_name: str, task: str, *, limits: RunLimits | None = None,
        auto_approve: bool | None = None, source: str = "api",
    ) -> RunResult:
        """Create a run and execute it to completion."""
        _, state, spec, limits = self._create_run(agent_name, task, limits, auto_approve, source)
        return await self._execute(state, spec, limits)

    def start(self, agent_name: str, task: str, *, limits: RunLimits | None = None) -> str:
        """Create a run and execute it in the background. Returns the run id immediately."""
        run_id, state, spec, limits = self._create_run(agent_name, task, limits, None, "api")
        self._spawn(run_id, state, spec, limits)
        return run_id

    async def resume(self, run_id: str) -> RunResult:
        """Continue a failed or interrupted run from its last checkpoint."""
        state, spec, limits = self._prepare_resume(run_id)
        return await self._execute(state, spec, limits)

    def start_resume(self, run_id: str) -> str:
        state, spec, limits = self._prepare_resume(run_id)
        self._spawn(run_id, state, spec, limits)
        return run_id

    def cancel(self, run_id: str) -> bool:
        task = self._tasks.get(run_id)
        if task is None or task.done():
            return False
        task.cancel()
        return True

    def is_active(self, run_id: str) -> bool:
        task = self._tasks.get(run_id)
        return task is not None and not task.done()

    def mark_interrupted(self) -> int:
        """At startup: runs left 'running' by a dead process become 'interrupted' (resumable).

        Only safe with a single server process; see docs/ARCHITECTURE.md.
        """
        rows = self.store.runs_with_status(["pending", "running", "awaiting_approval"])
        for row in rows:
            self.store.update_run(row["id"], status=RunStatus.INTERRUPTED.value)
        return len(rows)

    async def shutdown(self) -> None:
        for task in list(self._tasks.values()):
            task.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks.values(), return_exceptions=True)

    # ------------------------------------------------------------------ set-up helpers
    def _create_run(
        self, agent_name: str, task: str, limits: RunLimits | None, auto_approve: bool | None,
        source: str,
    ) -> tuple[str, RunState, AgentSpec, RunLimits]:
        spec = self.agents.get_spec(agent_name)
        self.agents.get_adapter(agent_name)  # fail early if the agent's code is not loaded
        limits = limits or spec.limits
        run_id = new_id("run_")
        self.store.create_run(run_id, agent_name, task, limits.model_dump(), source)
        state = RunState(
            run_id=run_id, agent=agent_name, task=task, auto_approve=auto_approve,
            messages=[{"role": "user", "content": task, "kind": "task"}],
        )
        return run_id, state, spec, limits

    def _prepare_resume(self, run_id: str) -> tuple[RunState, AgentSpec, RunLimits]:
        row = self.store.get_run(run_id)
        if row is None:
            raise RunNotFound(f"Run '{run_id}' does not exist")
        if self.is_active(run_id):
            raise RunStateError("The run is still active")
        status, reason = row["status"], row["termination_reason"]
        resumable = status in (RunStatus.FAILED.value, RunStatus.INTERRUPTED.value) or (
            status == RunStatus.TERMINATED.value and reason == "cancelled"
        )
        if not resumable:
            raise RunStateError(
                f"Only failed, interrupted or cancelled runs can be resumed (this one is {status}"
                + (f": {reason}" if reason else "") + ")"
            )
        checkpoint = self.checkpoints.load(run_id)
        if checkpoint is None:
            raise RunStateError("No checkpoint was saved for this run")
        state = RunState(**checkpoint)
        state.consecutive_failures = 0
        spec = self.agents.get_spec(state.agent)
        self.agents.get_adapter(state.agent)
        limits = RunLimits(**(row["limits"] or {}))
        self.store.add_audit("run_resumed", run_id=run_id, agent=state.agent)
        return state, spec, limits

    def _spawn(self, run_id: str, state: RunState, spec: AgentSpec, limits: RunLimits) -> None:
        task = asyncio.create_task(self._execute(state, spec, limits), name=f"run-{run_id}")
        self._tasks[run_id] = task

        def _done(finished: asyncio.Task[RunResult]) -> None:
            self._tasks.pop(run_id, None)
            if not finished.cancelled() and finished.exception():
                log.error("run %s crashed: %s", run_id, finished.exception())

        task.add_done_callback(_done)

    # ------------------------------------------------------------------ main execution
    async def _execute(self, state: RunState, spec: AgentSpec, limits: RunLimits) -> RunResult:
        started = time.monotonic()
        base_elapsed = state.elapsed_s
        self.store.update_run(state.run_id, status=RunStatus.RUNNING.value, finished_at=None)
        self.store.add_audit("run_started", run_id=state.run_id, agent=spec.name,
                             detail={"task": truncate(state.task, 300)})
        outcome = Outcome(RunStatus.FAILED, "internal_error")
        try:
            with self.obs.span("agent.run", **{"agent.name": spec.name, "run.id": state.run_id}) as span:
                outcome = await self._loop(state, spec, limits, started, base_elapsed)
                span.set_attribute("run.status", outcome.status.value)
        except asyncio.CancelledError:
            outcome = Outcome(RunStatus.TERMINATED, "cancelled", "Run was cancelled")
            self._finish(state, spec, outcome, started, base_elapsed)
            raise
        except Exception as exc:  # noqa: BLE001 - a bug must fail the run, not the server
            log.exception("unexpected error in run %s", state.run_id)
            outcome = Outcome(RunStatus.FAILED, "internal_error", f"{type(exc).__name__}: {exc}")
        return self._finish(state, spec, outcome, started, base_elapsed)

    async def _loop(
        self, state: RunState, spec: AgentSpec, limits: RunLimits, started: float, base_elapsed: float
    ) -> Outcome:
        adapter = self.agents.get_adapter(spec.name)
        if not state.memories_loaded:
            state.memories = [m.content for m in self.memory.recall(spec.name, state.task)]
            state.memories_loaded = True

        while True:
            state.elapsed_s = base_elapsed + (time.monotonic() - started) - state.approval_wait_s
            if stop := self._check_limits(state, limits):
                return self._guardrail(state, stop)

            # 1. ask the agent what to do next -----------------------------------------
            tools = self.tools.specs(spec.allowed_tools)
            system_prompt = adapter.system_prompt(tools)
            try:
                built = self.context.build(system_prompt, state.messages, state.memories,
                                           limits.max_context_tokens)
            except ContextOverflow as exc:
                self.obs.record(state.run_id, state.step, "error", name="context_overflow",
                                ok=False, data={"error": str(exc)})
                return Outcome(RunStatus.FAILED, "context_overflow", str(exc))
            ctx = AgentContext(
                run_id=state.run_id, agent_name=spec.name, task=state.task, step=state.step,
                system_prompt=system_prompt, messages=built.messages, tools=tools,
                memories=built.memories_used,
            )
            iteration = state.step
            state.step += 1
            try:
                decision, latency_ms = await self._ask_agent(state, spec, adapter, ctx, limits, built)
            except InvalidDecision as exc:
                stop = self._on_invalid_decision(state, spec, iteration, exc, limits)
                if stop:
                    return stop
                self._checkpoint(state)
                continue
            except AgentNotAvailable as exc:
                state.step = iteration  # the decision never happened, so a resume asks again
                return Outcome(RunStatus.FAILED, "agent_not_available", str(exc))
            except AgentGuardError as exc:  # LLM unreachable after retries, circuit open, ...
                state.step = iteration
                state.retries += exc.attempts - 1
                self.obs.record(state.run_id, iteration, "error", name=exc.code, ok=False,
                                data={"error": str(exc), "attempts": exc.attempts})
                return Outcome(RunStatus.FAILED, exc.code, str(exc))

            self._account(state, spec, decision.usage)
            self.obs.record(
                state.run_id, iteration, "decision", name=decision.model or spec.model, ok=True,
                data={"thought": truncate(decision.thought, 500), "raw": truncate(decision.raw, 1500),
                      "tool": decision.tool_call.tool if decision.tool_call else None,
                      "args": decision.tool_call.args if decision.tool_call else None,
                      "final": decision.is_final, "context_tokens": built.tokens,
                      "context_dropped": built.dropped},
                latency_ms=latency_ms, usage=decision.usage,
                cost_usd=estimate_cost(spec.model, decision.usage),
            )
            state.messages.append({"role": "assistant", "content": self._decision_text(decision),
                                   "kind": "decision"})

            # 2a. final answer: validate before declaring success ----------------------
            if decision.is_final:
                try:
                    self.validator.validate(spec, decision.final_answer)
                except OutputValidationError as exc:
                    stop = self._on_failure(
                        state, limits, iteration, "validation", "final_answer", str(exc),
                        feedback=f"HARNESS FEEDBACK: your final answer was rejected: {exc}. "
                                 "Give a corrected final answer or use a tool.",
                    )
                    if stop:
                        return stop
                    self._checkpoint(state)
                    continue
                state.answer = decision.final_answer
                self.obs.record(state.run_id, iteration, "final", name="final_answer", ok=True,
                                data={"answer": truncate(state.answer or "", MAX_RECORDED_CHARS)})
                self._checkpoint(state)
                return Outcome(RunStatus.SUCCEEDED)

            # 2b. tool call -------------------------------------------------------------
            stop = await self._handle_tool_call(state, spec, decision, iteration, limits)
            if stop:
                self._checkpoint(state)
                return stop
            self._checkpoint(state)

    # ------------------------------------------------------------------ agent & tool steps
    async def _ask_agent(
        self, state: RunState, spec: AgentSpec, adapter: Any, ctx: AgentContext,
        limits: RunLimits, built: Any,
    ) -> tuple[Decision, float]:
        started = time.monotonic()
        with self.obs.span("llm.decide", **{"gen_ai.request.model": spec.model,
                                            "gen_ai.system": spec.provider}) as span:
            outcome = await self.recovery.call(
                f"llm:{spec.provider}", lambda: adapter.decide(ctx), timeout_s=limits.llm_timeout_s
            )
            decision: Decision = outcome.value
            span.set_attribute("gen_ai.usage.input_tokens", decision.usage.input_tokens)
            span.set_attribute("gen_ai.usage.output_tokens", decision.usage.output_tokens)
        state.retries += outcome.attempts - 1
        return decision, (time.monotonic() - started) * 1000

    def _on_invalid_decision(
        self, state: RunState, spec: AgentSpec, iteration: int, exc: InvalidDecision, limits: RunLimits
    ) -> Outcome | None:
        if exc.usage is not None:
            self._account(state, spec, exc.usage)
        state.messages.append({"role": "assistant", "content": truncate(exc.raw or "(no reply)", 500),
                               "kind": "decision"})
        return self._on_failure(
            state, limits, iteration, "decision", "invalid_decision", str(exc),
            feedback=f"HARNESS FEEDBACK: {exc}. Reply with exactly one JSON object as described.",
            data={"raw": truncate(exc.raw, 1000)}, usage=exc.usage,
            cost=estimate_cost(spec.model, exc.usage) if exc.usage else 0.0,
        )

    async def _handle_tool_call(
        self, state: RunState, spec: AgentSpec, decision: Decision, iteration: int, limits: RunLimits
    ) -> Outcome | None:
        """Run one proposed tool call through every guardrail. Returns an Outcome to stop the run."""
        call = decision.tool_call
        assert call is not None
        signature = f"{call.tool}:{canonical_json(call.args)}"

        # loop & budget guards (before anything is executed)
        state.call_history.append(signature)
        if loop := detect_loop(state.call_history, limits.loop_repeat_threshold):
            return self._guardrail(state, ("loop_detected", loop))
        if state.tool_calls >= limits.max_tool_calls:
            return self._guardrail(
                state, ("max_tool_calls", f"Tool call limit of {limits.max_tool_calls} reached"))
        state.tool_calls += 1

        def fail(kind: str, error: str, feedback: str | None = None, **data: Any) -> Outcome | None:
            return self._on_failure(
                state, limits, iteration, "tool", call.tool, error, sig=signature,
                feedback=feedback or f"OBSERVATION (tool={call.tool}, ok=false): ERROR: {error}",
                data={"tool": call.tool, "args": call.args, "error_kind": kind, **data},
            )

        # unknown tool = the model made it up (a "tool hallucination")
        try:
            tool = self.tools.get(call.tool)
        except ToolNotFound as exc:
            known = ", ".join(self.tools.names())
            return fail("unknown_tool", str(exc),
                        f"HARNESS FEEDBACK: tool '{call.tool}' does not exist. Available tools: {known}.")

        # permission check
        try:
            self.security.authorize(spec, tool, state.run_id)
        except PermissionDenied as exc:
            return fail("permission_denied", str(exc),
                        f"HARNESS FEEDBACK: permission denied: {exc}. Choose another approach.")

        # input validation
        try:
            tool.validate_input(call.args)
        except ToolValidationError as exc:
            return fail("invalid_input", str(exc))

        # human approval for sensitive operations
        if self.security.needs_approval(spec, tool):
            self.store.update_run(state.run_id, status=RunStatus.AWAITING_APPROVAL.value)
            waiting_since = time.monotonic()
            try:
                approval = await self.security.request_approval(
                    state.run_id, spec, tool, call.args, auto_decision=state.auto_approve)
            finally:
                state.approval_wait_s += time.monotonic() - waiting_since
                self.store.update_run(state.run_id, status=RunStatus.RUNNING.value)
            self.obs.record(
                state.run_id, iteration, "approval", name=call.tool, ok=approval.approved,
                data={"approval_id": approval.approval_id, "reason": approval.reason, "args": call.args})
            if not approval.approved:
                # A refusal is not the agent's fault, so it does not count as a failure.
                reason = approval.reason or "no reason given"
                state.messages.append({
                    "role": "user", "kind": "feedback",
                    "content": f"HARNESS FEEDBACK: a human reviewer DENIED the call to '{call.tool}' "
                               f"({reason}). Do not retry it; choose another approach or explain."})
                return None

        # execute with timeout / retry / circuit breaker
        started = time.monotonic()
        try:
            with self.obs.span(f"tool.{call.tool}", **{"tool.name": call.tool}):
                outcome = await self.recovery.call(
                    f"tool:{call.tool}", lambda: tool.run(call.args), timeout_s=tool.spec.timeout_s)
        except AgentGuardError as exc:
            state.retries += exc.attempts - 1
            return fail(exc.code, str(exc), latency_ms=(time.monotonic() - started) * 1000,
                        attempts=exc.attempts)
        latency_ms = (time.monotonic() - started) * 1000
        state.retries += outcome.attempts - 1

        try:
            tool.validate_output(outcome.value)
        except ToolValidationError as exc:
            return fail("invalid_output", str(exc), latency_ms=latency_ms)

        text = outcome.value if isinstance(outcome.value, str) else json.dumps(outcome.value, default=str)
        state.consecutive_failures = 0
        self.obs.record(
            state.run_id, iteration, "tool", name=call.tool, ok=True, latency_ms=latency_ms,
            data={"tool": call.tool, "args": call.args, "output": truncate(text, MAX_RECORDED_CHARS),
                  "attempts": outcome.attempts})
        state.messages.append({
            "role": "user", "kind": "observation", "tool": call.tool, "sig": signature,
            "content": f"OBSERVATION (tool={call.tool}, ok=true): {text}"})
        return None

    # ------------------------------------------------------------------ bookkeeping
    def _on_failure(
        self, state: RunState, limits: RunLimits, iteration: int, type_: str, name: str, error: str,
        *, feedback: str, sig: str | None = None, data: dict[str, Any] | None = None,
        usage: Usage | None = None, cost: float = 0.0,
    ) -> Outcome | None:
        """Record a failed step, tell the agent, and stop the run if failures keep piling up."""
        state.failures += 1
        state.consecutive_failures += 1
        payload = {"error": error, **(data or {})}
        latency = float(payload.pop("latency_ms", 0.0))
        self.obs.record(state.run_id, iteration, type_, name=name, ok=False, data=payload,
                        latency_ms=latency, usage=usage, cost_usd=cost)
        message: dict[str, Any] = {"role": "user", "content": feedback, "kind": "feedback"}
        if sig and feedback.startswith("OBSERVATION"):
            message.update(kind="observation", tool=name, sig=sig)
        state.messages.append(message)
        if state.consecutive_failures >= limits.max_consecutive_failures:
            return self._guardrail(state, (
                "repeated_failures",
                f"{state.consecutive_failures} failures in a row; last error: {error}"))
        if state.failures >= limits.max_total_failures:
            return self._guardrail(state, (
                "too_many_failures", f"{state.failures} failures in this run; last error: {error}"))
        return None

    def _guardrail(self, state: RunState, stop: tuple[str, str]) -> Outcome:
        reason, message = stop
        self.obs.record(state.run_id, state.step, "guardrail", name=reason, ok=False,
                        data={"message": message})
        return Outcome(RunStatus.TERMINATED, reason, message)

    @staticmethod
    def _check_limits(state: RunState, limits: RunLimits) -> tuple[str, str] | None:
        if state.step >= limits.max_steps:
            return "max_steps", f"Step limit of {limits.max_steps} reached without a final answer"
        if state.elapsed_s > limits.max_duration_s:
            return "max_duration", f"Time limit of {limits.max_duration_s}s exceeded"
        if state.input_tokens + state.output_tokens > limits.max_total_tokens:
            return "max_tokens", f"Token limit of {limits.max_total_tokens} exceeded"
        if state.cost_usd > limits.max_cost_usd:
            return "max_cost", f"Cost limit of ${limits.max_cost_usd:.4f} exceeded"
        return None

    @staticmethod
    def _account(state: RunState, spec: AgentSpec, usage: Usage) -> None:
        state.input_tokens += usage.input_tokens
        state.output_tokens += usage.output_tokens
        state.cost_usd += estimate_cost(spec.model, usage)

    @staticmethod
    def _decision_text(decision: Decision) -> str:
        if decision.raw:
            return truncate(decision.raw, 2000)
        if decision.tool_call:
            return json.dumps({"tool": decision.tool_call.tool, "args": decision.tool_call.args})
        return json.dumps({"final_answer": decision.final_answer})

    def _checkpoint(self, state: RunState) -> None:
        """Save state after every step so a crash loses at most one step of work."""
        self.checkpoints.save(state.run_id, state.model_dump(mode="json"))
        self.memory.save_short_term(state.run_id, state.messages)
        self.store.update_run(
            state.run_id, steps=state.step, tool_calls=state.tool_calls, failures=state.failures,
            retries=state.retries, input_tokens=state.input_tokens, output_tokens=state.output_tokens,
            cost_usd=state.cost_usd)

    def _finish(
        self, state: RunState, spec: AgentSpec, outcome: Outcome, started: float, base_elapsed: float
    ) -> RunResult:
        duration = base_elapsed + (time.monotonic() - started)
        succeeded = outcome.status == RunStatus.SUCCEEDED
        incident = state.failures > 0 or state.retries > 0
        recovered = succeeded and incident
        self.store.update_run(
            state.run_id, status=outcome.status.value, answer=state.answer if succeeded else None,
            error=None if succeeded else outcome.message, termination_reason=outcome.reason,
            finished_at=time.time(), steps=state.step, tool_calls=state.tool_calls,
            failures=state.failures, retries=state.retries, recovered=recovered,
            input_tokens=state.input_tokens, output_tokens=state.output_tokens,
            cost_usd=state.cost_usd)
        # keep the final state resumable (failed/cancelled) and inspectable
        self.checkpoints.save(state.run_id, state.model_dump(mode="json"))
        self.store.add_audit("run_finished", run_id=state.run_id, agent=spec.name,
                             detail={"status": outcome.status.value, "reason": outcome.reason})
        if succeeded and spec.config.get("remember_runs"):
            self.memory.remember(spec.name, f"Task: {state.task}\nResult: {state.answer}", kind="episode")
        self.memory.clear_short_term(state.run_id)
        return RunResult(
            run_id=state.run_id, agent=spec.name, status=outcome.status,
            answer=state.answer if succeeded else None, error=None if succeeded else outcome.message,
            termination_reason=outcome.reason, steps=state.step, tool_calls=state.tool_calls,
            failures=state.failures, recovered=recovered, input_tokens=state.input_tokens,
            output_tokens=state.output_tokens, cost_usd=state.cost_usd, duration_s=duration)
