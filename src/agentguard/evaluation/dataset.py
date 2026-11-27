"""Benchmark datasets: a list of tasks plus what a correct run looks like."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, Field


class BenchmarkCase(BaseModel):
    id: str
    task: str
    expected_answer: str | None = None  # case-insensitive substring, or a number to match
    expected_tools: list[str] | None = None  # tools a good agent uses (order ignored)
    must_contain: list[str] = Field(default_factory=list)
    must_not_contain: list[str] = Field(default_factory=list)
    approve: bool = True  # automatic decision if the agent needs human approval during the benchmark
    tags: list[str] = Field(default_factory=list)


class BenchmarkDataset(BaseModel):
    name: str
    description: str = ""
    cases: list[BenchmarkCase]

    @classmethod
    def load(cls, path: Path) -> BenchmarkDataset:
        return cls(**json.loads(path.read_text(encoding="utf-8")))


def list_datasets(directory: Path) -> list[dict[str, object]]:
    found = []
    for path in sorted(directory.glob("*.json")) if directory.is_dir() else []:
        try:
            dataset = BenchmarkDataset.load(path)
        except (ValueError, OSError):
            continue
        found.append({"name": dataset.name, "description": dataset.description,
                      "cases": len(dataset.cases), "file": path.name})
    return found


def load_dataset(directory: Path, name: str) -> BenchmarkDataset:
    """Find a dataset by its ``name`` (not file name) inside ``directory``."""
    for path in sorted(directory.glob("*.json")) if directory.is_dir() else []:
        try:
            dataset = BenchmarkDataset.load(path)
        except (ValueError, OSError):
            continue
        if dataset.name == name:
            return dataset
    raise FileNotFoundError(f"Benchmark dataset '{name}' not found in {directory}")
