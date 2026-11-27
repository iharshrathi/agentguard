"""Small helpers used across modules."""

from __future__ import annotations

import json
import math
import time
import uuid
from typing import Any


def new_id(prefix: str = "") -> str:
    return f"{prefix}{uuid.uuid4().hex[:12]}"


def now() -> float:
    """Current time as epoch seconds (all timestamps in the database use this)."""
    return time.time()


def count_tokens(text: str) -> int:
    """Cheap token estimate (~4 characters per token). Good enough for budgeting."""
    return max(1, math.ceil(len(text) / 4)) if text else 0


def canonical_json(value: Any) -> str:
    """Stable JSON used to compare tool calls (key order does not matter)."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def truncate(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 15] + "...[truncated]"
