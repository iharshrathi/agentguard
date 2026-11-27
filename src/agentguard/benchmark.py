"""Repeatable benchmark runner: compare agent configurations on a dataset.

By default it compares three *simulated* models (strong / average / weak) that need no API
key. That demonstrates how the harness copes with mistakes; it says nothing about real LLM
quality. Add real models with ``--model openai:gpt-4o-mini`` or ``--model gemini:gemini-2.0-flash``.
"""

from __future__ import annotations

import asyncio
import json
import tempfile
from pathlib import Path

from agentguard.config import Settings
from agentguard.container import build_container
from agentguard.evaluation.dataset import load_dataset
from agentguard.evaluation.engine import EvalReport
from agentguard.models import AgentSpec

TOOLS = ["calculator", "read_file", "send_email"]
SIMULATED_PROFILES = {"sim-strong": 0.0, "sim-average": 0.2, "sim-weak": 0.45}

COLUMNS = [
    ("runs", "runs"), ("task_completion_rate", "completed"), ("output_correctness_rate", "correct"),
    ("tool_selection_accuracy", "tool choice"), ("tool_success_rate", "tool ok"),
    ("hallucination_rate", "halluc."), ("recovery_success_rate", "recovered"),
    ("avg_duration_s", "avg s"), ("avg_tokens", "avg tokens"), ("avg_cost_usd", "avg $"),
]


def _fmt(value: object) -> str:
    if value is None:
        return "-"
    return f"{value:.4g}" if isinstance(value, float) else str(value)


def to_markdown(report: EvalReport) -> str:
    header = "| agent | " + " | ".join(label for _, label in COLUMNS) + " |"
    divider = "|---|" + "---|" * len(COLUMNS)
    rows = [
        f"| {agent} | " + " | ".join(_fmt(metrics.get(key)) for key, _ in COLUMNS) + " |"
        for agent, metrics in report.summary.items()
    ]
    return "\n".join([
        f"### Dataset `{report.dataset}` - {report.repeats} repeat(s) per case", "", header, divider, *rows,
    ])


async def run_benchmark(
    dataset_name: str = "core", repeats: int = 5, seed: int = 1,
    real_models: list[str] | None = None, benchmarks_dir: Path = Path("benchmarks"),
) -> EvalReport:
    with tempfile.TemporaryDirectory() as workspace:
        notes = Path(workspace) / "notes"
        notes.mkdir()
        (notes / "welcome.txt").write_text("Welcome to AgentGuard\n", encoding="utf-8")
        settings = Settings(database_url="sqlite://", workspace_dir=workspace, approval_poll_s=0.01)
        container = build_container(settings)
        try:
            names = []
            for name, error_rate in SIMULATED_PROFILES.items():
                spec = AgentSpec(
                    name=name, provider="simulated", model=f"mock-{name.split('-')[1]}", role="operator",
                    allowed_tools=TOOLS, config={"error_rate": error_rate, "seed": seed})
                container.agents.register(spec)
                names.append(name)
            for item in real_models or []:
                provider, _, model = item.partition(":")
                name = f"{provider}-{model}"
                container.agents.register(AgentSpec(
                    name=name, provider=provider, model=model, role="operator", allowed_tools=TOOLS))
                names.append(name)
            dataset = load_dataset(benchmarks_dir, dataset_name)
            return await container.evaluation.evaluate(dataset, names, repeats=repeats)
        finally:
            container.close()


def save_report(report: EvalReport, output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"{report.dataset}.json"
    md_path = output_dir / f"{report.dataset}.md"
    json_path.write_text(json.dumps(
        {"dataset": report.dataset, "repeats": report.repeats, "summary": report.summary,
         "cases": [c.to_dict() for c in report.cases]}, indent=2), encoding="utf-8")
    md_path.write_text(to_markdown(report) + "\n", encoding="utf-8")
    return json_path, md_path


def run_sync(**kwargs) -> EvalReport:
    return asyncio.run(run_benchmark(**kwargs))
