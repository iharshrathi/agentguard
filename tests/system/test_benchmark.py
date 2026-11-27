"""Repeatable benchmark experiments: same seed -> same results, better agent -> better scores."""

from __future__ import annotations

from pathlib import Path

from agentguard.benchmark import run_benchmark, save_report, to_markdown

BENCHMARKS = Path(__file__).resolve().parents[2] / "benchmarks"
DETERMINISTIC = ("task_completion_rate", "output_correctness_rate", "tool_selection_accuracy",
                 "tool_success_rate", "hallucination_rate", "recovery_success_rate", "total_tokens")


async def test_same_seed_gives_identical_metrics():
    a = await run_benchmark(repeats=2, seed=5, benchmarks_dir=BENCHMARKS)
    b = await run_benchmark(repeats=2, seed=5, benchmarks_dir=BENCHMARKS)
    for agent in a.summary:
        assert {k: a.summary[agent][k] for k in DETERMINISTIC} == {k: b.summary[agent][k] for k in DETERMINISTIC}


async def test_stronger_agents_score_higher():
    report = await run_benchmark(repeats=4, seed=1, benchmarks_dir=BENCHMARKS)
    strong, average, weak = (report.summary[n] for n in ("sim-strong", "sim-average", "sim-weak"))
    assert strong["output_correctness_rate"] == 1.0 and strong["hallucination_rate"] == 0.0
    assert strong["output_correctness_rate"] >= average["output_correctness_rate"] > weak["output_correctness_rate"]
    assert weak["hallucination_rate"] > strong["hallucination_rate"]
    assert weak["tool_success_rate"] < strong["tool_success_rate"] or weak["runs_with_incidents"] > 0
    # the harness keeps even the weak agent mostly alive: it recovers from many of its mistakes
    assert weak["recovery_success_rate"] > 0
    assert weak["avg_cost_usd"] > 0 and strong["avg_cost_usd"] > 0


async def test_report_is_saved_and_rendered(tmp_path):
    report = await run_benchmark(repeats=1, benchmarks_dir=BENCHMARKS)
    json_path, md_path = save_report(report, tmp_path)
    assert json_path.exists() and "sim-strong" in md_path.read_text()
    assert to_markdown(report).startswith("### Dataset `core`")
