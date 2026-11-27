"""The shipped examples must keep working (they are the first thing a beginner runs)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("script,expected", [
    ("quickstart.py", "status : succeeded"),
    ("custom_tool_and_agent.py", "It is sunny in Pune"),
    ("langgraph_agent.py", "The answer is 42"),
])
def test_example_runs(script, expected, tmp_path):
    if script == "langgraph_agent.py":
        pytest.importorskip("langgraph")
    result = subprocess.run([sys.executable, str(ROOT / "examples" / script)], cwd=tmp_path,
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert expected in result.stdout
