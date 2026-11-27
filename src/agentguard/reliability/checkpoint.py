"""Checkpoints: durable snapshots of a run so it can be resumed after a crash or outage."""

from __future__ import annotations

from typing import Any

from agentguard.storage.store import Store


class CheckpointManager:
    def __init__(self, store: Store):
        self.store = store

    def save(self, run_id: str, state: dict[str, Any]) -> None:
        self.store.save_checkpoint(run_id, state)

    def load(self, run_id: str) -> dict[str, Any] | None:
        return self.store.load_checkpoint(run_id)
