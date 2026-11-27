"""Infinite-loop detection for tool calls."""

from __future__ import annotations


def detect_loop(history: list[str], threshold: int) -> str | None:
    """Return a description if the tail of ``history`` is one call (or a short cycle of up to
    3 calls) repeated ``threshold`` times in a row, otherwise None.

    ``history`` holds call signatures such as ``calculator:{"expression":"1+1"}``.
    """
    if threshold < 2:
        return None
    for period in (1, 2, 3):
        needed = period * threshold
        if len(history) < needed:
            continue
        tail = history[-needed:]
        if tail == tail[:period] * threshold:
            what = "the same tool call" if period == 1 else f"the same cycle of {period} tool calls"
            return f"Loop detected: {what} repeated {threshold} times ({' -> '.join(tail[:period])})"
    return None
