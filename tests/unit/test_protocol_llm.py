from __future__ import annotations

import json

import httpx
import pytest

from agentguard.adapters.protocol import build_system_prompt, parse_decision
from agentguard.config import Settings
from agentguard.errors import ConfigurationError, InvalidDecision, LLMError, OutputValidationError
from agentguard.evaluation.analysis import analyze_run, detect_hallucinations
from agentguard.evaluation.dataset import BenchmarkCase
from agentguard.evaluation.engine import CaseResult, is_correct, summarize
from agentguard.llm.factory import build_provider
from agentguard.llm.gemini_provider import GeminiProvider
from agentguard.llm.mock import ScriptedLLM, SimulatedLLM
from agentguard.llm.openai_provider import OpenAIProvider
from agentguard.llm.pricing import estimate_cost, lookup_price
from agentguard.models import AgentSpec, Usage
from agentguard.reliability.validation import OutputValidator


class TestParseDecision:
    def test_tool_call(self):
        d = parse_decision('{"thought": "t", "tool": "calculator", "args": {"expression": "1+1"}}')
        assert d.tool_call.tool == "calculator" and d.tool_call.args == {"expression": "1+1"}

    def test_final_answer(self):
        assert parse_decision('{"final_answer": "done"}').final_answer == "done"

    def test_markdown_fenced_json(self):
        assert parse_decision('Sure!\n```json\n{"final_answer": "x"}\n```').final_answer == "x"

    def test_json_surrounded_by_prose(self):
        assert parse_decision('I will answer: {"final_answer": "x"} thanks').is_final

    def test_action_wrapper_tolerated(self):
        d = parse_decision({"action": {"tool": "t", "args": {}}})
        assert d.tool_call.tool == "t"

    def test_non_string_final_answer_is_serialised(self):
        assert parse_decision({"final_answer": {"a": 1}}).final_answer == '{"a": 1}'

    @pytest.mark.parametrize("bad", [
        "not json at all", "[1, 2]", "{}", '{"tool": "a", "final_answer": "b"}',
        '{"tool": ""}', '{"tool": "a", "args": [1]}', '{"tool": 5}',
    ])
    def test_invalid_replies_rejected(self, bad):
        with pytest.raises(InvalidDecision):
            parse_decision(bad)

    def test_system_prompt_lists_tools(self):
        prompt = build_system_prompt("Be nice.", [{"name": "calc", "description": "adds", "input_schema": {}}])
        assert "Be nice." in prompt and "- calc: adds" in prompt


def transport(handler):
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


class TestProviders:
    async def test_openai_success(self):
        def handler(request):
            body = json.loads(request.content)
            assert body["messages"][0]["role"] == "system" and request.headers["authorization"] == "Bearer k"
            return httpx.Response(200, json={"model": "gpt-4o-mini", "choices": [{"message": {"content": "hi"}}],
                                             "usage": {"prompt_tokens": 7, "completion_tokens": 2}})

        llm = OpenAIProvider("k", client=transport(handler))
        r = await llm.complete([{"role": "system", "content": "s"}], model="gpt-4o-mini")
        assert r.text == "hi" and r.usage == Usage(input_tokens=7, output_tokens=2)

    async def test_openai_reasoning_models_get_no_temperature(self):
        seen = {}

        def handler(request):
            seen.update(json.loads(request.content))
            return httpx.Response(200, json={"choices": [{"message": {"content": "x"}}]})

        await OpenAIProvider("k", client=transport(handler)).complete([], model="o3-mini")
        assert "temperature" not in seen

    @pytest.mark.parametrize("status,retryable", [(429, True), (503, True), (400, False), (401, False)])
    async def test_http_errors_classified(self, status, retryable):
        llm = OpenAIProvider("k", client=transport(lambda r: httpx.Response(status, text="err")))
        with pytest.raises(LLMError) as info:
            await llm.complete([], model="m")
        assert info.value.retryable is retryable

    async def test_network_error_is_retryable(self):
        def handler(request):
            raise httpx.ConnectError("down")

        with pytest.raises(LLMError) as info:
            await OpenAIProvider("k", client=transport(handler)).complete([], model="m")
        assert info.value.retryable

    async def test_malformed_response_shape(self):
        llm = OpenAIProvider("k", client=transport(lambda r: httpx.Response(200, json={"oops": 1})))
        with pytest.raises(LLMError, match="shape"):
            await llm.complete([], model="m")

    async def test_gemini_merges_roles_and_extracts_text(self):
        seen = {}

        def handler(request):
            seen.update(json.loads(request.content))
            assert request.headers["x-goog-api-key"] == "k"
            return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "he"}, {"text": "llo"}]}}],
                                             "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 1}})

        llm = GeminiProvider("k", client=transport(handler))
        messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "a"},
                    {"role": "user", "content": "b"}, {"role": "assistant", "content": "c"}]
        r = await llm.complete(messages, model="gemini-2.0-flash")
        assert r.text == "hello" and r.usage.input_tokens == 5
        assert seen["systemInstruction"]["parts"][0]["text"] == "sys"
        assert [c["role"] for c in seen["contents"]] == ["user", "model"]
        assert "a\n\nb" in seen["contents"][0]["parts"][0]["text"]

    async def test_gemini_blocked_response(self):
        llm = GeminiProvider("k", client=transport(lambda r: httpx.Response(200, json={"promptFeedback": {}})))
        with pytest.raises(LLMError, match="no usable candidate"):
            await llm.complete([{"role": "user", "content": "x"}], model="m")

    async def test_scripted_llm_follows_step_and_repeats_last(self):
        llm = ScriptedLLM([{"final_answer": "a"}, {"final_answer": "b"}])
        assert json.loads((await llm.complete([], model="m", metadata={"step": 1})).text)["final_answer"] == "b"
        assert json.loads((await llm.complete([], model="m", metadata={"step": 9})).text)["final_answer"] == "b"

    async def test_scripted_error_entry(self):
        with pytest.raises(LLMError) as info:
            await ScriptedLLM([{"__error__": "down", "retryable": True}]).complete([], model="m")
        assert info.value.retryable

    async def test_simulated_llm_is_deterministic_per_seed(self):
        messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "Calculate 2 + 2"}]
        a = [(await SimulatedLLM(0.5, seed=3).complete(messages, model="m")).text for _ in range(1)]
        b = [(await SimulatedLLM(0.5, seed=3).complete(messages, model="m")).text for _ in range(1)]
        assert a == b

    def test_factory(self):
        s = Settings(openai_api_key="", gemini_api_key="g", _env_file=None)
        with pytest.raises(ConfigurationError, match="OPENAI_API_KEY"):
            build_provider(AgentSpec(name="a", provider="openai"), s)
        assert build_provider(AgentSpec(name="a", provider="gemini"), s).name == "gemini"
        assert build_provider(AgentSpec(name="a", provider="mock"), s).name == "mock"
        with pytest.raises(ConfigurationError, match="Unknown provider"):
            build_provider(AgentSpec(name="a", provider="skynet"), s)

    def test_pricing(self):
        assert lookup_price("gpt-4o-mini-2024-07-18") == lookup_price("gpt-4o-mini")
        assert estimate_cost("gpt-4o-mini", Usage(input_tokens=1_000_000, output_tokens=1_000_000)) == pytest.approx(0.75)
        assert estimate_cost("unknown-model", Usage(input_tokens=5, output_tokens=5)) == 0.0


class TestOutputValidator:
    def spec(self, **rules):
        return AgentSpec(name="a", config={"output": rules})

    def test_rules(self):
        v = OutputValidator()
        v.validate(self.spec(), "fine")
        for answer, rules in [("", {}), ("  ", {}), ("abc", {"min_length": 5}), ("abc", {"must_contain": ["xyz"]}),
                              ("secret", {"must_not_contain": ["SECRET"]}), ("abc", {"regex": r"^\d+$"}),
                              ("nope", {"json_schema": {"type": "object"}}),
                              ('{"a": 1}', {"json_schema": {"type": "object", "required": ["b"]}})]:
            with pytest.raises(OutputValidationError):
                v.validate(self.spec(**rules), answer)

    def test_valid_json_schema_and_custom_check(self):
        v = OutputValidator()
        v.validate(self.spec(json_schema={"type": "object", "required": ["a"]}), '{"a": 1}')
        v.add_check(lambda answer, agent: "no cats" if "cat" in answer else None)
        with pytest.raises(OutputValidationError, match="no cats"):
            v.validate(self.spec(), "a cat")


def case(**kw):
    return BenchmarkCase(id="c", task="t", **kw)


class TestEvaluationMetrics:
    def test_is_correct(self):
        assert is_correct(case(expected_answer="87"), "The result is 87")
        assert is_correct(case(expected_answer="87"), "The result is 87.0")
        assert not is_correct(case(expected_answer="87"), "The result is 870")
        assert is_correct(case(expected_answer="hello"), "HELLO there")
        assert not is_correct(case(expected_answer="x"), None)
        assert not is_correct(case(must_contain=["a", "b"]), "a only")
        assert not is_correct(case(must_not_contain=["bad"]), "this is BAD")
        assert is_correct(case(), "anything non-empty")

    def test_hallucination_detection(self):
        steps = [
            {"type": "tool", "name": "calculator", "ok": True, "data": {"output": "87"}},
            {"type": "tool", "name": "magic", "ok": False, "data": {"error_kind": "unknown_tool"}},
            {"type": "tool", "name": "calculator", "ok": False, "data": {"error_kind": "tool_execution_error"}},
        ]
        flags = detect_hallucinations("Calculate 12 * 7 + 3", steps, "The result is 87")
        assert flags == ["invalid tool call: magic (unknown_tool)"]  # 87 is grounded, 12/7/3 are in the task
        assert any("4242" in f for f in detect_hallucinations("Say hi", [], "The answer is 4242"))
        assert detect_hallucinations("Say hi", [], "Hello!") == []

    def test_summarize(self):
        def res(**kw):
            base = dict(agent="a", case_id="c", repeat=0, run_id="r", status="succeeded", termination_reason=None,
                        completed=True, correct=True, tools_used=[], tool_selection=1.0, tool_calls=2,
                        tool_successes=2, hallucinations=[], duration_s=1.0, tokens=100, cost_usd=0.01,
                        incident=False, recovered=False)
            return CaseResult(**{**base, **kw})

        m = summarize([res(), res(completed=False, correct=False, tool_successes=1, hallucinations=["x"],
                               incident=True, recovered=False, tool_selection=0.5),
                       res(incident=True, recovered=True)])
        assert m["runs"] == 3
        assert m["task_completion_rate"] == pytest.approx(0.6667, abs=1e-3)
        assert m["tool_success_rate"] == pytest.approx(5 / 6, abs=1e-3)
        assert m["hallucination_rate"] == pytest.approx(0.3333, abs=1e-3)
        assert m["recovery_success_rate"] == 0.5
        assert m["avg_cost_usd"] == 0.01 and m["tool_selection_accuracy"] == pytest.approx(0.8333, abs=1e-3)
        assert summarize([]) == {"runs": 0}

    def test_analysis_explains_termination(self):
        run = {"task": "t", "status": "terminated", "termination_reason": "loop_detected", "answer": None,
               "error": "Loop detected"}
        steps = [{"idx": 1, "type": "tool", "name": "x", "ok": False, "data": {"error_kind": "tool_execution_error", "error": "boom"}}]
        result = analyze_run(run, steps)
        assert "repeating" in result["summary"] and result["failed_steps"][0]["error"] == "boom"
        ok = analyze_run({"task": "t", "status": "succeeded", "termination_reason": None, "answer": "a"}, [])
        assert "without incidents" in ok["summary"]
