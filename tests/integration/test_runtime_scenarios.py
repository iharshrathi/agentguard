"""The ten scenarios from the project brief, exercised through the real runtime."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from typing import Any, TypedDict

import pytest

from agentguard.adapters.generic import CallableAgent, LangGraphAdapter
from agentguard.adapters.native import LLMAgentAdapter
from agentguard.errors import LLMError, RunStateError
from agentguard.llm.mock import ScriptedLLM
from agentguard.models import AgentSpec, RunLimits, RunStatus
from agentguard.tools.registry import Tool, ToolSpec
from tests.conftest import calc, final


class GraphState(TypedDict, total=False):
    """State schema for the LangGraph example agent (keys match what the harness passes in)."""

    task: str
    messages: list
    tools: list
    memories: list
    step: int
    decision: dict[str, Any]
    usage: dict[str, int]


async def wait_until(predicate: Callable[[], bool], timeout: float = 3.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError("condition not met in time")
        await asyncio.sleep(0.01)


@pytest.fixture
def extra_tools(container):
    """Misbehaving tools for failure testing. ``state['flaky_calls']`` counts invocations."""
    from agentguard.errors import ToolExecutionError

    state = {"flaky_calls": 0, "slow_calls": 0}

    async def slow() -> str:
        state["slow_calls"] += 1
        await asyncio.sleep(1)
        return "never"

    def flaky() -> str:
        state["flaky_calls"] += 1
        if state["flaky_calls"] < 3:
            raise ToolExecutionError("503 service unavailable", retryable=True)
        return "recovered"

    def always_fail(n: int = 0) -> str:
        raise ToolExecutionError(f"permanent failure {n}")

    def big(n: int) -> str:
        return "x" * 800 + str(n)

    async def sleepy() -> str:
        await asyncio.sleep(0.1)
        return "done"

    for name, handler, timeout in [("slow", slow, 0.05), ("flaky", flaky, 5), ("always_fail", always_fail, 5),
                                   ("big", big, 5), ("sleepy", sleepy, 5)]:
        container.tools.register(Tool(ToolSpec(name=name, description=name, timeout_s=timeout), handler))
    return state


def steps_of(container, run_id, type_=None):
    steps = container.store.list_steps(run_id)
    return [s for s in steps if type_ is None or s["type"] == type_]


# ---------------------------------------------------------------- 1. successful execution
class TestSuccessfulExecution:
    async def test_tool_then_answer(self, container, register):
        register("a", [calc("12 * 7 + 3"), final("The result is 87")])
        result = await container.runtime.run("a", "Calculate 12 * 7 + 3")
        assert result.status == RunStatus.SUCCEEDED
        assert result.answer == "The result is 87"
        assert (result.steps, result.tool_calls, result.failures) == (2, 1, 0)
        assert result.input_tokens > 0 and not result.recovered

    async def test_trace_records_every_step(self, container, register):
        register("a", [calc("1+1"), final("2")])
        result = await container.runtime.run("a", "1+1?")
        assert [s["type"] for s in steps_of(container, result.run_id)] == ["decision", "tool", "decision", "final"]
        tool_step = steps_of(container, result.run_id, "tool")[0]
        assert tool_step["ok"] and tool_step["data"]["output"] == "2" and tool_step["latency_ms"] >= 0
        row = container.store.get_run(result.run_id)
        assert row["status"] == "succeeded" and row["finished_at"] is not None and row["answer"] == "2"

    async def test_answer_without_tools(self, container, register):
        register("a", [final("hello")])
        result = await container.runtime.run("a", "say hello")
        assert result.status == RunStatus.SUCCEEDED and result.tool_calls == 0

    async def test_cost_estimated_from_model_price(self, container, register):
        register("a", [final("x")], model="mock-strong")
        assert (await container.runtime.run("a", "x")).cost_usd > 0

    async def test_audit_trail(self, container, register):
        register("a", [calc("1+1"), final("2")])
        result = await container.runtime.run("a", "x")
        actions = [a["action"] for a in reversed(container.store.list_audit(result.run_id))]
        assert actions == ["run_started", "allowed", "run_finished"]

    async def test_checkpoint_saved(self, container, register):
        register("a", [calc("1+1"), final("2")])
        result = await container.runtime.run("a", "x")
        checkpoint = container.store.load_checkpoint(result.run_id)
        assert checkpoint["answer"] == "2" and checkpoint["tool_calls"] == 1

    async def test_final_answer_is_validated_before_success(self, container, register):
        register("a", [final("four"), final("The answer is 4")], config={"output": {"must_contain": ["4"]}})
        result = await container.runtime.run("a", "2+2")
        assert result.status == RunStatus.SUCCEEDED and result.answer == "The answer is 4"
        assert result.failures == 1 and result.recovered
        assert steps_of(container, result.run_id, "validation")[0]["ok"] is False

    async def test_unknown_agent(self, container):
        from agentguard.errors import AgentNotFound

        with pytest.raises(AgentNotFound):
            await container.runtime.run("ghost", "x")


# ---------------------------------------------------------------- 2. invalid tool calls
class TestInvalidToolCalls:
    async def test_hallucinated_tool_is_rejected_and_agent_recovers(self, container, register):
        register("a", [{"tool": "magic_solver", "args": {}}, calc("2+2"), final("4")])
        result = await container.runtime.run("a", "2+2")
        assert result.status == RunStatus.SUCCEEDED and result.recovered
        bad = steps_of(container, result.run_id, "tool")[0]
        assert bad["ok"] is False and bad["data"]["error_kind"] == "unknown_tool"

    async def test_invalid_arguments_rejected_before_execution(self, container, register):
        register("a", [{"tool": "calculator", "args": {}}, calc("1+1"), final("2")])
        result = await container.runtime.run("a", "x")
        bad = steps_of(container, result.run_id, "tool")[0]
        assert bad["data"]["error_kind"] == "invalid_input" and "expression" in bad["data"]["error"]
        assert result.status == RunStatus.SUCCEEDED

    async def test_tool_output_failing_schema_is_a_failure(self, container, register):
        container.tools.register(Tool(
            ToolSpec(name="liar", description="x", output_schema={"type": "integer"}), lambda: "not an int"))
        register("a", [{"tool": "liar", "args": {}}, final("gave up")], tools=("liar",))
        result = await container.runtime.run("a", "x")
        assert steps_of(container, result.run_id, "tool")[0]["data"]["error_kind"] == "invalid_output"

    async def test_tool_error_becomes_observation_for_the_agent(self, container, register):
        register("a", [calc("1/0"), final("cannot divide by zero")])
        result = await container.runtime.run("a", "1/0")
        assert result.status == RunStatus.SUCCEEDED and result.failures == 1
        assert "Division by zero" in steps_of(container, result.run_id, "tool")[0]["data"]["error"]


# ---------------------------------------------------------------- 3. API timeouts
class TestTimeouts:
    async def test_slow_tool_times_out_after_retries(self, container, register, extra_tools):
        register("a", [{"tool": "slow", "args": {}}, final("the tool is down")], tools=("slow",))
        result = await container.runtime.run("a", "x")
        assert result.status == RunStatus.SUCCEEDED and result.failures == 1
        step = steps_of(container, result.run_id, "tool")[0]
        assert step["data"]["error_kind"] == "tool_timeout" and step["data"]["attempts"] == 3
        assert extra_tools["slow_calls"] == 3

    async def test_transient_failure_is_retried_transparently(self, container, register, extra_tools):
        register("a", [{"tool": "flaky", "args": {}}, final("recovered")], tools=("flaky",))
        result = await container.runtime.run("a", "x")
        assert result.status == RunStatus.SUCCEEDED and result.failures == 0
        assert result.recovered  # it needed retries
        assert steps_of(container, result.run_id, "tool")[0]["data"]["attempts"] == 3
        assert container.store.get_run(result.run_id)["retries"] == 2

    async def test_llm_that_hangs_is_cut_off(self, container):
        class Hanging(ScriptedLLM):
            async def complete(self, *a, **k):
                await asyncio.sleep(5)

        spec = AgentSpec(name="h", provider="mock", limits=RunLimits(llm_timeout_s=0.05))
        container.agents.register(spec, adapter=LLMAgentAdapter(spec, Hanging()))
        result = await container.runtime.run("h", "x")
        assert result.status == RunStatus.FAILED and result.termination_reason == "tool_timeout"


# ---------------------------------------------------------------- 4. repeated tool failures
class TestRepeatedFailures:
    async def test_consecutive_failures_terminate_the_run(self, container, register, extra_tools):
        script = [{"tool": "always_fail", "args": {"n": i}} for i in range(10)]
        register("a", script, tools=("always_fail",))
        result = await container.runtime.run("a", "x")
        assert result.status == RunStatus.TERMINATED and result.termination_reason == "repeated_failures"
        assert result.failures == 3 and "permanent failure" in result.error

    async def test_success_resets_the_consecutive_counter(self, container, register, extra_tools):
        script = [{"tool": "always_fail", "args": {"n": 1}}, {"tool": "always_fail", "args": {"n": 2}},
                  calc("1+1"), {"tool": "always_fail", "args": {"n": 3}}, final("done")]
        register("a", script, tools=("always_fail", "calculator"))
        result = await container.runtime.run("a", "x")
        assert result.status == RunStatus.SUCCEEDED and result.failures == 3

    async def test_total_failure_budget(self, container, register, extra_tools):
        script = [x for i in range(10) for x in ({"tool": "always_fail", "args": {"n": i}}, calc(f"{i}+1"))]
        register("a", script, tools=("always_fail", "calculator"), limits=RunLimits(max_total_failures=3))
        result = await container.runtime.run("a", "x")
        assert result.termination_reason == "too_many_failures"


# ---------------------------------------------------------------- 5. incorrect LLM responses
class TestIncorrectLlmResponses:
    async def test_garbage_then_valid_reply(self, container, register):
        register("a", ["Sure, the answer is probably 4!", final("4")])
        result = await container.runtime.run("a", "2+2")
        assert result.status == RunStatus.SUCCEEDED and result.recovered
        assert steps_of(container, result.run_id, "decision")[0]["ok"] is False

    async def test_endless_garbage_terminates(self, container, register):
        register("a", ["not json"])
        result = await container.runtime.run("a", "x")
        assert result.status == RunStatus.TERMINATED and result.termination_reason == "repeated_failures"
        assert result.input_tokens > 0  # the wasted calls are still billed in the totals

    async def test_ambiguous_reply_rejected(self, container, register):
        register("a", [{"tool": "calculator", "args": {"expression": "1"}, "final_answer": "both"}, final("ok")])
        result = await container.runtime.run("a", "x")
        assert result.failures == 1 and result.status == RunStatus.SUCCEEDED

    async def test_transient_llm_errors_are_retried(self, container):
        calls = {"n": 0}

        class Flaky(ScriptedLLM):
            async def complete(self, *a, **k):
                calls["n"] += 1
                if calls["n"] < 3:
                    raise LLMError("rate limited", retryable=True)
                return await super().complete(*a, **k)

        spec = AgentSpec(name="f", provider="mock")
        container.agents.register(spec, adapter=LLMAgentAdapter(spec, Flaky([final("ok")])))
        result = await container.runtime.run("f", "x")
        assert result.status == RunStatus.SUCCEEDED and result.recovered and calls["n"] == 3


# ---------------------------------------------------------------- 6. unauthorized tool access
class TestUnauthorizedAccess:
    async def test_tool_outside_allowlist_is_blocked_and_audited(self, container, register, settings):
        (container.tools.get("read_file"))  # exists, but the agent is not allowed to use it
        register("a", [{"tool": "read_file", "args": {"path": "secret.txt"}}, final("I could not read it")])
        result = await container.runtime.run("a", "read secret.txt")
        assert result.status == RunStatus.SUCCEEDED
        step = steps_of(container, result.run_id, "tool")[0]
        assert step["data"]["error_kind"] == "permission_denied"
        denied = [a for a in container.store.list_audit(result.run_id) if a["action"] == "denied"]
        assert denied and denied[0]["tool"] == "read_file"

    async def test_role_without_permission_cannot_write(self, container, register, tmp_path):
        register("a", [{"tool": "write_file", "args": {"path": "x.txt", "content": "pwned"}}, final("blocked")],
                 tools=("write_file",), role="reader")
        result = await container.runtime.run("a", "write a file", auto_approve=True)
        assert steps_of(container, result.run_id, "tool")[0]["data"]["error_kind"] == "permission_denied"
        assert not (tmp_path / "workspace" / "x.txt").exists()

    async def test_permission_checked_before_approval_is_requested(self, container, register):
        register("a", [{"tool": "send_email", "args": {"to": "a@b.co", "subject": "s", "body": "b"}}, final("no")],
                 tools=("send_email",), role="reader")
        await container.runtime.run("a", "x")
        assert container.store.list_approvals() == []

    async def test_registering_unknown_tool_fails_fast(self, container):
        from agentguard.errors import ConfigurationError

        with pytest.raises(ConfigurationError, match="unknown tools"):
            container.agents.register(AgentSpec(name="a", allowed_tools=["does_not_exist"]))


# ---------------------------------------------------------------- 7. infinite loops
class TestInfiniteLoops:
    async def test_identical_calls_are_stopped_before_the_third_executes(self, container, register):
        register("a", [calc("1+1")])  # script repeats its last entry forever
        result = await container.runtime.run("a", "x")
        assert result.status == RunStatus.TERMINATED and result.termination_reason == "loop_detected"
        assert result.tool_calls == 2
        assert steps_of(container, result.run_id, "guardrail")[0]["name"] == "loop_detected"

    async def test_alternating_cycle_detected(self, container, register):
        register("a", [calc("1+1"), calc("2+2")] * 6)
        result = await container.runtime.run("a", "x")
        assert result.termination_reason == "loop_detected" and "cycle" in result.error

    async def test_step_limit(self, container, register):
        register("a", [calc(f"{i}+1") for i in range(20)], limits=RunLimits(max_steps=3))
        result = await container.runtime.run("a", "x")
        assert result.termination_reason == "max_steps" and result.steps == 3

    async def test_tool_call_limit(self, container, register):
        register("a", [calc("1+1"), calc("2+2"), final("x")], limits=RunLimits(max_tool_calls=1))
        result = await container.runtime.run("a", "x")
        assert result.termination_reason == "max_tool_calls" and result.tool_calls == 1

    async def test_token_budget(self, container, register):
        register("a", [calc("1+1"), final("x")], limits=RunLimits(max_total_tokens=50))
        assert (await container.runtime.run("a", "x")).termination_reason == "max_tokens"

    async def test_cost_budget(self, container, register):
        register("a", [calc("1+1"), final("x")], model="mock-strong", limits=RunLimits(max_cost_usd=1e-7))
        assert (await container.runtime.run("a", "x")).termination_reason == "max_cost"

    async def test_time_budget(self, container, register, extra_tools):
        register("a", [{"tool": "sleepy", "args": {}}, final("x")], tools=("sleepy",),
                 limits=RunLimits(max_duration_s=0.05))
        assert (await container.runtime.run("a", "x")).termination_reason == "max_duration"


# ---------------------------------------------------------------- 8. context overflow
class TestContextOverflow:
    async def test_task_that_cannot_fit_fails_cleanly(self, container, register):
        register("a", [final("x")], limits=RunLimits(max_context_tokens=60))
        result = await container.runtime.run("a", "task")
        assert result.status == RunStatus.FAILED and result.termination_reason == "context_overflow"
        assert steps_of(container, result.run_id, "error")[0]["name"] == "context_overflow"

    async def test_long_history_is_trimmed_not_fatal(self, container, register, extra_tools):
        script = [{"tool": "big", "args": {"n": i}} for i in range(4)] + [final("done")]
        register("a", script, tools=("big",), limits=RunLimits(max_context_tokens=1000))
        result = await container.runtime.run("a", "x")
        assert result.status == RunStatus.SUCCEEDED
        assert any(s["data"]["context_dropped"] > 0 for s in steps_of(container, result.run_id, "decision"))

    async def test_huge_task_is_rejected_not_silently_cut(self, container, register):
        register("a", [final("x")])
        result = await container.runtime.run("a", "word " * 20_000)
        assert result.termination_reason == "context_overflow"


# ---------------------------------------------------------------- 9. recovery after failure
class OutageLLM(ScriptedLLM):
    """Works for the first decision, then the provider goes down until ``down`` is cleared."""

    down = True

    async def complete(self, messages, *, model, temperature=0.0, max_tokens=1024, metadata=None):
        if self.down and (metadata or {}).get("step", 0) >= 1:
            raise LLMError("provider outage", retryable=True)
        return await super().complete(messages, model=model, metadata=metadata)


class TestRecovery:
    async def test_resume_from_checkpoint_after_outage(self, container):
        llm = OutageLLM([calc("6 * 7"), final("42")])
        spec = AgentSpec(name="r", provider="mock", allowed_tools=["calculator"])
        container.agents.register(spec, adapter=LLMAgentAdapter(spec, llm))

        failed = await container.runtime.run("r", "6 times 7")
        assert failed.status == RunStatus.FAILED and failed.termination_reason == "llm_error"
        assert failed.tool_calls == 1

        llm.down = False
        resumed = await container.runtime.resume(failed.run_id)
        assert resumed.status == RunStatus.SUCCEEDED and resumed.answer == "42"
        assert resumed.tool_calls == 1  # the finished tool call was NOT repeated
        assert len(steps_of(container, failed.run_id, "tool")) == 1
        assert container.store.get_run(failed.run_id)["recovered"] is True

    async def test_circuit_breaker_opens_during_long_outage(self, container):
        class Down(ScriptedLLM):
            calls = 0

            async def complete(self, *args, **kwargs):
                self.calls += 1
                raise LLMError("provider outage", retryable=True)

        llm = Down([final("2")])
        spec = AgentSpec(name="r", provider="mock")
        container.agents.register(spec, adapter=LLMAgentAdapter(spec, llm))
        await container.runtime.run("r", "x")  # 3 failed attempts
        await container.runtime.run("r", "x")  # 2 more attempts open the breaker (threshold 5)
        assert container.recovery.breakers.states()["llm:mock"] == "open"
        calls_before = llm.calls
        result = await container.runtime.run("r", "x")
        assert result.termination_reason == "circuit_open" and llm.calls == calls_before  # not even tried

    async def test_succeeded_runs_cannot_be_resumed(self, container, register):
        register("a", [final("x")])
        result = await container.runtime.run("a", "x")
        with pytest.raises(RunStateError, match="Only failed"):
            await container.runtime.resume(result.run_id)

    async def test_guardrail_terminations_cannot_be_resumed(self, container, register):
        register("a", [calc("1+1")])
        result = await container.runtime.run("a", "x")  # loop_detected
        with pytest.raises(RunStateError, match="loop_detected"):
            await container.runtime.resume(result.run_id)

    async def test_interrupted_runs_are_marked_at_startup(self, container):
        container.store.create_run("run_dead", "a", "t", {})
        container.store.update_run("run_dead", status="running")
        assert container.runtime.mark_interrupted() == 1
        assert container.store.get_run("run_dead")["status"] == "interrupted"
        with pytest.raises(RunStateError, match="No checkpoint"):
            await container.runtime.resume("run_dead")

    async def test_cancel_stops_a_running_run(self, container, register, extra_tools):
        async def forever() -> str:
            await asyncio.sleep(30)
            return "never"

        container.tools.register(Tool(ToolSpec(name="forever", description="x", timeout_s=30), forever))
        register("a", [{"tool": "forever", "args": {}}], tools=("forever",))
        run_id = container.runtime.start("a", "x")
        await wait_until(lambda: container.store.get_run(run_id)["status"] == "running")
        await asyncio.sleep(0.05)
        assert container.runtime.cancel(run_id)
        await wait_until(lambda: not container.runtime.is_active(run_id))
        row = container.store.get_run(run_id)
        assert row["status"] == "terminated" and row["termination_reason"] == "cancelled"
        assert container.runtime.cancel(run_id) is False


# ---------------------------------------------------------------- 10. human approval workflows
class TestHumanApproval:
    EMAIL = {"tool": "send_email", "args": {"to": "bob@example.com", "subject": "Hi", "body": "Hello"}}

    def agent(self, register, **kw):
        return register("mailer", [self.EMAIL, final("Email sent")], tools=("send_email",), role="operator", **kw)

    async def pending_approval(self, container) -> dict:
        await wait_until(lambda: container.store.list_approvals("pending"))
        return container.store.list_approvals("pending")[0]

    async def test_approved_call_executes(self, container, register):
        self.agent(register)
        run_id = container.runtime.start("mailer", "email bob")
        approval = await self.pending_approval(container)
        assert container.store.get_run(run_id)["status"] == "awaiting_approval"
        assert approval["tool"] == "send_email" and approval["args"]["to"] == "bob@example.com"
        assert container.outbox.sent == []  # nothing happens before approval
        container.security.decide(approval["id"], True, "alice", "ok")
        await wait_until(lambda: not container.runtime.is_active(run_id))
        assert container.store.get_run(run_id)["status"] == "succeeded"
        assert container.outbox.sent[0]["to"] == "bob@example.com"
        actions = [a["action"] for a in container.store.list_audit(run_id)]
        assert "approval_requested" in actions and "approved" in actions

    async def test_denied_call_never_executes(self, container, register):
        register("mailer", [self.EMAIL, final("I was not allowed to send it")], tools=("send_email",), role="operator")
        run_id = container.runtime.start("mailer", "email bob")
        approval = await self.pending_approval(container)
        container.security.decide(approval["id"], False, "alice", "not now")
        await wait_until(lambda: not container.runtime.is_active(run_id))
        row = container.store.get_run(run_id)
        assert row["status"] == "succeeded" and row["failures"] == 0  # a refusal is not an agent failure
        assert container.outbox.sent == []
        assert "DENIED" in json.dumps(container.store.load_checkpoint(run_id)["messages"])

    async def test_unanswered_request_times_out_as_denied(self, container, register):
        container.security.approval_timeout_s = 0.1
        register("mailer", [self.EMAIL, final("no approval")], tools=("send_email",), role="operator")
        result = await container.runtime.run("mailer", "email bob")
        assert result.status == RunStatus.SUCCEEDED and container.outbox.sent == []
        assert container.store.list_approvals()[0]["reason"] == "approval timed out"

    async def test_time_waiting_for_a_human_is_not_counted_against_the_time_limit(self, container, register):
        register("mailer", [self.EMAIL, final("sent")], tools=("send_email",), role="operator",
                 limits=RunLimits(max_duration_s=0.2))
        run_id = container.runtime.start("mailer", "email bob")
        approval = await self.pending_approval(container)
        await asyncio.sleep(0.4)  # longer than the limit
        container.security.decide(approval["id"], True, "alice")
        await wait_until(lambda: not container.runtime.is_active(run_id))
        assert container.store.get_run(run_id)["status"] == "succeeded"

    async def test_benchmark_auto_approval_is_audited(self, container, register):
        self.agent(register)
        result = await container.runtime.run("mailer", "email bob", auto_approve=True)
        assert result.status == RunStatus.SUCCEEDED and len(container.outbox.sent) == 1
        assert container.store.list_approvals()[0]["decided_by"] == "auto(benchmark)"

    async def test_extra_approval_rules_from_config(self, container, register):
        register("a", [calc("1+1"), final("2")], config={"approval_required_tools": ["calculator"]})
        run_id = container.runtime.start("a", "x")
        approval = await self.pending_approval(container)
        assert approval["tool"] == "calculator"
        container.security.decide(approval["id"], True, "alice")
        await wait_until(lambda: not container.runtime.is_active(run_id))


# ---------------------------------------------------------------- framework independence & memory
class TestFrameworkAdapters:
    async def test_plain_function_agent(self, container):
        def brain(ctx):
            return {"tool": "calculator", "args": {"expression": "6*7"}} if ctx.step == 0 else {"final_answer": "42"}

        container.agents.register(AgentSpec(name="fn", framework="callable", allowed_tools=["calculator"]),
                                  adapter=CallableAgent(brain))
        result = await container.runtime.run("fn", "6*7")
        assert result.status == RunStatus.SUCCEEDED and result.answer == "42"

    async def test_async_function_agent_still_gets_guardrails(self, container):
        async def brain(ctx):
            return {"tool": "read_file", "args": {"path": "x"}} if ctx.step == 0 else {"final_answer": "blocked"}

        container.agents.register(AgentSpec(name="fn", framework="callable", allowed_tools=["calculator"]),
                                  adapter=CallableAgent(brain))
        result = await container.runtime.run("fn", "x")
        assert steps_of(container, result.run_id, "tool")[0]["data"]["error_kind"] == "permission_denied"

    async def test_langgraph_graph(self, container):
        pytest.importorskip("langgraph")
        from langgraph.graph import END, START, StateGraph

        def decide(state: GraphState) -> GraphState:
            if state["step"] == 0:
                return {"decision": {"tool": "calculator", "args": {"expression": "6*7"}},
                        "usage": {"input_tokens": 10, "output_tokens": 5}}
            return {"decision": {"final_answer": "42"}, "usage": {"input_tokens": 12, "output_tokens": 3}}

        builder = StateGraph(GraphState)
        builder.add_node("decide", decide)
        builder.add_edge(START, "decide")
        builder.add_edge("decide", END)

        container.agents.register(AgentSpec(name="lg", framework="langgraph", allowed_tools=["calculator"]),
                                  adapter=LangGraphAdapter(builder.compile()))
        result = await container.runtime.run("lg", "6*7")
        assert result.status == RunStatus.SUCCEEDED and result.answer == "42"
        assert result.input_tokens == 22 and result.output_tokens == 8

    async def test_graph_without_decision_is_an_invalid_reply(self, container):
        class BadGraph:
            async def ainvoke(self, state):
                return {"nothing": 1}

        container.agents.register(AgentSpec(name="bad", framework="langgraph"), adapter=LangGraphAdapter(BadGraph()))
        result = await container.runtime.run("bad", "x")
        assert result.termination_reason == "repeated_failures"

    async def test_code_agents_must_be_registered_from_python(self, container):
        from agentguard.errors import AgentNotAvailable

        with pytest.raises(AgentNotAvailable, match="registry.register"):
            container.agents.register(AgentSpec(name="x", framework="langgraph"))


class TestMemoryIntegration:
    async def test_recalled_memory_reaches_the_agent(self, container):
        seen = {}

        def brain(ctx):
            seen["memories"] = ctx.memories
            seen["first_message"] = ctx.messages[0]["content"]
            return {"final_answer": "ok"}

        container.agents.register(AgentSpec(name="m", framework="callable"), adapter=CallableAgent(brain))
        container.memory.remember("m", "The production database is PostgreSQL 16")
        container.memory.remember("m", "Alice likes tea")
        await container.runtime.run("m", "Which database does production use?")
        assert seen["memories"] == ["The production database is PostgreSQL 16"]
        assert "PostgreSQL 16" in seen["first_message"] and "tea" not in seen["first_message"]

    async def test_successful_runs_can_be_remembered(self, container, register):
        register("a", [final("The capital of France is Paris")], config={"remember_runs": True})
        await container.runtime.run("a", "capital of France?")
        assert container.memory.recall("a", "what is the capital of France")
        register("b", [final("x")])  # default: nothing is remembered
        await container.runtime.run("b", "capital of Spain?")
        assert not container.store.list_memories("b")
