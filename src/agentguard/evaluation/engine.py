"""Evaluation Engine: run agents on a benchmark dataset and measure how well they did."""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass, field
from typing import Any

from agentguard.evaluation.analysis import detect_hallucinations
from agentguard.evaluation.dataset import BenchmarkCase, BenchmarkDataset
from agentguard.models import RunLimits, RunStatus
from agentguard.runtime.runtime import ExecutionRuntime
from agentguard.storage.store import Store

_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


def is_correct(case: BenchmarkCase, answer: str | None) -> bool:
    """Check an answer against the case's expectations (all given checks must pass)."""
    if not answer or not answer.strip():
        return False
    lowered = answer.lower()
    if case.expected_answer and not _matches_expected(case.expected_answer.strip(), answer):
        return False
    if any(text.lower() not in lowered for text in case.must_contain):
        return False
    return not any(text.lower() in lowered for text in case.must_not_contain)


def _matches_expected(expected: str, answer: str) -> bool:
    """Numbers must match exactly as numbers ('87' must not match '870'); text is a substring."""
    try:
        target = float(expected)
    except ValueError:
        return expected.lower() in answer.lower()
    return any(abs(float(n) - target) < 1e-9 for n in _NUMBER.findall(answer))


@dataclass
class CaseResult:
    agent: str
    case_id: str
    repeat: int
    run_id: str
    status: str
    termination_reason: str | None
    completed: bool
    correct: bool
    tools_used: list[str]
    tool_selection: float | None  # Jaccard overlap with expected tools; None if not specified
    tool_calls: int
    tool_successes: int
    hallucinations: list[str]
    duration_s: float
    tokens: int
    cost_usd: float
    incident: bool  # something went wrong (failure or retry) during the run
    recovered: bool  # ...and the run still succeeded

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


@dataclass
class EvalReport:
    dataset: str
    repeats: int
    summary: dict[str, dict[str, Any]] = field(default_factory=dict)  # agent -> metrics
    cases: list[CaseResult] = field(default_factory=list)


def summarize(results: list[CaseResult]) -> dict[str, Any]:
    """Aggregate per-run results into the headline metrics."""
    n = len(results)
    if n == 0:
        return {"runs": 0}

    def rate(count: int, total: int) -> float | None:
        return round(count / total, 4) if total else None

    selections = [r.tool_selection for r in results if r.tool_selection is not None]
    incidents = [r for r in results if r.incident]
    total_calls = sum(r.tool_calls for r in results)
    return {
        "runs": n,
        "task_completion_rate": rate(sum(r.completed for r in results), n),
        "output_correctness_rate": rate(sum(r.correct for r in results), n),
        "tool_selection_accuracy": round(sum(selections) / len(selections), 4) if selections else None,
        "tool_success_rate": rate(sum(r.tool_successes for r in results), total_calls),
        "hallucination_rate": rate(sum(bool(r.hallucinations) for r in results), n),
        "avg_duration_s": round(sum(r.duration_s for r in results) / n, 4),
        "avg_tokens": round(sum(r.tokens for r in results) / n, 1),
        "total_tokens": sum(r.tokens for r in results),
        "avg_cost_usd": round(sum(r.cost_usd for r in results) / n, 6),
        "total_cost_usd": round(sum(r.cost_usd for r in results), 6),
        "recovery_success_rate": rate(sum(r.recovered for r in incidents), len(incidents)),
        "runs_with_incidents": len(incidents),
    }


class EvaluationEngine:
    def __init__(self, runtime: ExecutionRuntime, store: Store):
        self.runtime = runtime
        self.store = store

    async def evaluate(
        self, dataset: BenchmarkDataset, agents: list[str], *, repeats: int = 1,
        limits: RunLimits | None = None, concurrency: int = 1, source: str = "eval",
    ) -> EvalReport:
        """Run every case ``repeats`` times for every agent. ``concurrency=1`` keeps runs
        sequential, which makes the built-in seeded simulated models reproducible."""
        semaphore = asyncio.Semaphore(max(1, concurrency))

        async def one(agent: str, case: BenchmarkCase, repeat: int) -> CaseResult:
            async with semaphore:
                return await self._run_case(agent, case, repeat, limits, source)

        jobs = [one(a, c, r) for a in agents for c in dataset.cases for r in range(repeats)]
        results = await asyncio.gather(*jobs)
        report = EvalReport(dataset.name, repeats, cases=list(results))
        for agent in agents:
            report.summary[agent] = summarize([r for r in results if r.agent == agent])
        return report

    async def run_stored(
        self, eval_id: str, dataset: BenchmarkDataset, agents: list[str], repeats: int,
        limits: RunLimits | None = None, concurrency: int = 1,
    ) -> None:
        """Run an evaluation and save the outcome under ``eval_id`` (used by the API)."""
        try:
            report = await self.evaluate(dataset, agents, repeats=repeats, limits=limits,
                                         concurrency=concurrency, source=f"eval:{eval_id}")
            self.store.finish_eval(eval_id, "completed", report.summary,
                                   [c.to_dict() for c in report.cases])
        except asyncio.CancelledError:
            self.store.finish_eval(eval_id, "cancelled", None, None)
            raise
        except Exception as exc:  # noqa: BLE001
            self.store.finish_eval(eval_id, "failed", {"error": f"{type(exc).__name__}: {exc}"}, None)

    async def _run_case(
        self, agent: str, case: BenchmarkCase, repeat: int, limits: RunLimits | None, source: str
    ) -> CaseResult:
        result = await self.runtime.run(agent, case.task, limits=limits,
                                        auto_approve=case.approve, source=source)
        steps = self.store.list_steps(result.run_id)
        tool_steps = [s for s in steps if s["type"] == "tool"]
        used = [s["name"] for s in tool_steps if s.get("name")]
        selection = None
        if case.expected_tools is not None:
            actual, expected = set(used), set(case.expected_tools)
            selection = len(actual & expected) / len(actual | expected) if actual | expected else 1.0
        run_row = self.store.get_run(result.run_id) or {}
        return CaseResult(
            agent=agent, case_id=case.id, repeat=repeat, run_id=result.run_id,
            status=result.status.value, termination_reason=result.termination_reason,
            completed=result.status == RunStatus.SUCCEEDED,
            correct=result.status == RunStatus.SUCCEEDED and is_correct(case, result.answer),
            tools_used=used, tool_selection=selection, tool_calls=len(tool_steps),
            tool_successes=sum(1 for s in tool_steps if s.get("ok")),
            hallucinations=detect_hallucinations(case.task, steps, result.answer),
            duration_s=result.duration_s, tokens=result.input_tokens + result.output_tokens,
            cost_usd=result.cost_usd,
            incident=bool(run_row.get("failures") or run_row.get("retries")),
            recovered=result.recovered,
        )
