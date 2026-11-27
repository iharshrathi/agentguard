"""Persistence layer (SQLAlchemy Core). Works with SQLite and PostgreSQL.

All methods return plain ``dict`` objects so the API can serialise them directly.
Timestamps are epoch seconds (floats) to stay portable across databases.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    Float,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    delete,
    func,
    insert,
    select,
    update,
)
from sqlalchemy.engine import Connection
from sqlalchemy.pool import StaticPool

from agentguard.models import AgentSpec
from agentguard.utils import new_id, now

metadata = MetaData()

agents_t = Table(
    "agents", metadata,
    Column("name", String(64), primary_key=True),
    Column("spec", JSON, nullable=False),
    Column("created_at", Float, nullable=False),
)

runs_t = Table(
    "runs", metadata,
    Column("id", String(32), primary_key=True),
    Column("agent", String(64), index=True, nullable=False),
    Column("task", Text, nullable=False),
    Column("status", String(24), index=True, nullable=False),
    Column("answer", Text),
    Column("error", Text),
    Column("termination_reason", String(64)),
    Column("started_at", Float, nullable=False),
    Column("finished_at", Float),
    Column("steps", Integer, default=0),
    Column("tool_calls", Integer, default=0),
    Column("failures", Integer, default=0),
    Column("retries", Integer, default=0),
    Column("recovered", Boolean, default=False),
    Column("input_tokens", Integer, default=0),
    Column("output_tokens", Integer, default=0),
    Column("cost_usd", Float, default=0.0),
    Column("limits", JSON),
    Column("source", String(64), index=True, default="api"),  # "api" or "eval:<id>"
)

steps_t = Table(
    "steps", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("run_id", String(32), index=True, nullable=False),
    Column("idx", Integer, nullable=False),
    Column("type", String(24), nullable=False),  # decision | tool | final | error | guardrail | approval
    Column("name", String(128)),
    Column("ok", Boolean),
    Column("data", JSON),
    Column("latency_ms", Float, default=0.0),
    Column("input_tokens", Integer, default=0),
    Column("output_tokens", Integer, default=0),
    Column("cost_usd", Float, default=0.0),
    Column("ts", Float, nullable=False),
)

audit_t = Table(
    "audit_log", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("run_id", String(32), index=True),
    Column("agent", String(64)),
    Column("tool", String(128)),
    Column("action", String(32), nullable=False),  # allowed | denied | approval_requested | ...
    Column("detail", JSON),
    Column("ts", Float, nullable=False),
)

approvals_t = Table(
    "approvals", metadata,
    Column("id", String(32), primary_key=True),
    Column("run_id", String(32), index=True, nullable=False),
    Column("agent", String(64)),
    Column("tool", String(128), nullable=False),
    Column("args", JSON),
    Column("status", String(16), index=True, nullable=False),  # pending | approved | denied
    Column("decided_by", String(64)),
    Column("reason", Text),
    Column("created_at", Float, nullable=False),
    Column("decided_at", Float),
)

checkpoints_t = Table(
    "checkpoints", metadata,
    Column("run_id", String(32), primary_key=True),
    Column("state", JSON, nullable=False),
    Column("updated_at", Float, nullable=False),
)

memories_t = Table(
    "memories", metadata,
    Column("id", String(32), primary_key=True),
    Column("agent", String(64), index=True, nullable=False),
    Column("kind", String(24), nullable=False),  # fact | episode
    Column("content", Text, nullable=False),
    Column("meta", JSON),
    Column("created_at", Float, nullable=False),
)

evals_t = Table(
    "evaluations", metadata,
    Column("id", String(32), primary_key=True),
    Column("dataset", String(128), nullable=False),
    Column("agents", JSON, nullable=False),
    Column("repeats", Integer, default=1),
    Column("status", String(16), nullable=False),
    Column("summary", JSON),  # {agent_name: metrics}
    Column("cases", JSON),  # per-case results
    Column("created_at", Float, nullable=False),
    Column("finished_at", Float),
)


class Store:
    def __init__(self, url: str):
        kwargs: dict[str, Any] = {}
        if url.startswith("sqlite"):
            kwargs["connect_args"] = {"check_same_thread": False}
            if ":memory:" in url or url in ("sqlite://", "sqlite:///"):
                kwargs["poolclass"] = StaticPool  # keep one in-memory DB for all connections
        self.engine = create_engine(url, future=True, **kwargs)
        self._lock = threading.Lock()  # SQLite allows one writer at a time
        # With one shared in-memory connection (StaticPool) a read in another thread would end the
        # connection's open transaction and silently roll back a concurrent, not yet committed
        # write. So for SQLite, reads take the same lock as writes.
        self._lock_reads = url.startswith("sqlite")

    def create_all(self) -> None:
        metadata.create_all(self.engine)

    def close(self) -> None:
        self.engine.dispose()

    # ---- small helpers ---------------------------------------------------
    def _insert(self, table: Table, values: dict[str, Any]) -> None:
        with self._lock, self.engine.begin() as conn:
            conn.execute(insert(table).values(**values))

    def _update(self, table: Table, where: Any, values: dict[str, Any]) -> None:
        with self._lock, self.engine.begin() as conn:
            conn.execute(update(table).where(where).values(**values))

    @contextmanager
    def _reader(self) -> Iterator[Connection]:
        """A connection for read-only queries (takes the lock on SQLite, see ``__init__``)."""
        with self._lock if self._lock_reads else nullcontext(), self.engine.connect() as conn:
            yield conn

    def _all(self, stmt: Any) -> list[dict[str, Any]]:
        with self._reader() as conn:
            return [dict(r._mapping) for r in conn.execute(stmt)]

    def _one(self, stmt: Any) -> dict[str, Any] | None:
        rows = self._all(stmt)
        return rows[0] if rows else None

    # ---- agents ----------------------------------------------------------
    def upsert_agent(self, spec: AgentSpec) -> None:
        payload = spec.model_dump(mode="json")
        with self._lock, self.engine.begin() as conn:
            exists = conn.execute(select(agents_t.c.name).where(agents_t.c.name == spec.name)).first()
            if exists:
                conn.execute(update(agents_t).where(agents_t.c.name == spec.name).values(spec=payload))
            else:
                conn.execute(insert(agents_t).values(name=spec.name, spec=payload, created_at=now()))

    def get_agent(self, name: str) -> AgentSpec | None:
        row = self._one(select(agents_t).where(agents_t.c.name == name))
        return AgentSpec(**row["spec"]) if row else None

    def list_agents(self) -> list[AgentSpec]:
        rows = self._all(select(agents_t).order_by(agents_t.c.created_at))
        return [AgentSpec(**r["spec"]) for r in rows]

    def delete_agent(self, name: str) -> bool:
        with self._lock, self.engine.begin() as conn:
            return conn.execute(delete(agents_t).where(agents_t.c.name == name)).rowcount > 0

    # ---- runs ------------------------------------------------------------
    def create_run(
        self, run_id: str, agent: str, task: str, limits: dict[str, Any], source: str = "api"
    ) -> None:
        self._insert(runs_t, {
            "id": run_id, "agent": agent, "task": task, "status": "pending",
            "started_at": now(), "limits": limits, "source": source,
        })

    def update_run(self, run_id: str, **fields: Any) -> None:
        self._update(runs_t, runs_t.c.id == run_id, fields)

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        return self._one(select(runs_t).where(runs_t.c.id == run_id))

    def list_runs(
        self, status: str | None = None, agent: str | None = None, limit: int = 100, offset: int = 0,
        include_eval: bool = False,
    ) -> list[dict[str, Any]]:
        stmt = select(runs_t).order_by(runs_t.c.started_at.desc()).limit(limit).offset(offset)
        if status:
            stmt = stmt.where(runs_t.c.status == status)
        if agent:
            stmt = stmt.where(runs_t.c.agent == agent)
        if not include_eval:
            stmt = stmt.where(runs_t.c.source == "api")
        return self._all(stmt)

    def runs_with_status(self, statuses: list[str]) -> list[dict[str, Any]]:
        return self._all(select(runs_t).where(runs_t.c.status.in_(statuses)))

    # ---- steps (execution trace) ----------------------------------------
    def add_step(self, run_id: str, idx: int, type_: str, **fields: Any) -> None:
        self._insert(steps_t, {"run_id": run_id, "idx": idx, "type": type_, "ts": now(), **fields})

    def list_steps(self, run_id: str) -> list[dict[str, Any]]:
        return self._all(select(steps_t).where(steps_t.c.run_id == run_id).order_by(steps_t.c.id))

    # ---- audit trail -----------------------------------------------------
    def add_audit(
        self, action: str, *, run_id: str | None = None, agent: str | None = None,
        tool: str | None = None, detail: dict[str, Any] | None = None,
    ) -> None:
        self._insert(audit_t, {
            "run_id": run_id, "agent": agent, "tool": tool, "action": action,
            "detail": detail or {}, "ts": now(),
        })

    def list_audit(self, run_id: str | None = None, limit: int = 200) -> list[dict[str, Any]]:
        stmt = select(audit_t).order_by(audit_t.c.id.desc()).limit(limit)
        if run_id:
            stmt = stmt.where(audit_t.c.run_id == run_id)
        return self._all(stmt)

    # ---- approvals -------------------------------------------------------
    def create_approval(self, run_id: str, agent: str, tool: str, args: dict[str, Any]) -> str:
        approval_id = new_id("apr_")
        self._insert(approvals_t, {
            "id": approval_id, "run_id": run_id, "agent": agent, "tool": tool, "args": args,
            "status": "pending", "created_at": now(),
        })
        return approval_id

    def get_approval(self, approval_id: str) -> dict[str, Any] | None:
        return self._one(select(approvals_t).where(approvals_t.c.id == approval_id))

    def list_approvals(
        self, status: str | None = None, run_id: str | None = None, limit: int = 100
    ) -> list[dict[str, Any]]:
        stmt = select(approvals_t).order_by(approvals_t.c.created_at.desc()).limit(limit)
        if status:
            stmt = stmt.where(approvals_t.c.status == status)
        if run_id:
            stmt = stmt.where(approvals_t.c.run_id == run_id)
        return self._all(stmt)

    def decide_approval(
        self, approval_id: str, status: str, decided_by: str, reason: str = ""
    ) -> bool:
        """Set the decision. Returns False if the approval is unknown or already decided."""
        with self._lock, self.engine.begin() as conn:
            result = conn.execute(
                update(approvals_t)
                .where(approvals_t.c.id == approval_id, approvals_t.c.status == "pending")
                .values(status=status, decided_by=decided_by, reason=reason, decided_at=now())
            )
            return result.rowcount > 0

    # ---- checkpoints -----------------------------------------------------
    def save_checkpoint(self, run_id: str, state: dict[str, Any]) -> None:
        with self._lock, self.engine.begin() as conn:
            exists = conn.execute(
                select(checkpoints_t.c.run_id).where(checkpoints_t.c.run_id == run_id)
            ).first()
            if exists:
                conn.execute(
                    update(checkpoints_t).where(checkpoints_t.c.run_id == run_id)
                    .values(state=state, updated_at=now())
                )
            else:
                conn.execute(
                    insert(checkpoints_t).values(run_id=run_id, state=state, updated_at=now())
                )

    def load_checkpoint(self, run_id: str) -> dict[str, Any] | None:
        row = self._one(select(checkpoints_t).where(checkpoints_t.c.run_id == run_id))
        return row["state"] if row else None

    # ---- long-term memory ------------------------------------------------
    def add_memory(
        self, agent: str, content: str, kind: str = "fact", meta: dict[str, Any] | None = None
    ) -> str:
        memory_id = new_id("mem_")
        self._insert(memories_t, {
            "id": memory_id, "agent": agent, "kind": kind, "content": content,
            "meta": meta or {}, "created_at": now(),
        })
        return memory_id

    def get_memory(self, memory_id: str) -> dict[str, Any] | None:
        return self._one(select(memories_t).where(memories_t.c.id == memory_id))

    def list_memories(self, agent: str | None = None) -> list[dict[str, Any]]:
        stmt = select(memories_t).order_by(memories_t.c.created_at)
        if agent:
            stmt = stmt.where(memories_t.c.agent == agent)
        return self._all(stmt)

    def delete_memory(self, memory_id: str) -> bool:
        with self._lock, self.engine.begin() as conn:
            return conn.execute(delete(memories_t).where(memories_t.c.id == memory_id)).rowcount > 0

    # ---- evaluations -----------------------------------------------------
    def create_eval(self, dataset: str, agents: list[str], repeats: int) -> str:
        eval_id = new_id("eval_")
        self._insert(evals_t, {
            "id": eval_id, "dataset": dataset, "agents": agents, "repeats": repeats,
            "status": "running", "created_at": now(),
        })
        return eval_id

    def finish_eval(self, eval_id: str, status: str, summary: Any, cases: Any) -> None:
        self._update(evals_t, evals_t.c.id == eval_id, {
            "status": status, "summary": summary, "cases": cases, "finished_at": now(),
        })

    def get_eval(self, eval_id: str) -> dict[str, Any] | None:
        return self._one(select(evals_t).where(evals_t.c.id == eval_id))

    def list_evals(self, limit: int = 50) -> list[dict[str, Any]]:
        rows = self._all(select(evals_t).order_by(evals_t.c.created_at.desc()).limit(limit))
        for r in rows:
            r.pop("cases", None)  # keep list responses small
        return rows

    # ---- dashboard metrics ----------------------------------------------
    def metrics_summary(self) -> dict[str, Any]:
        with self._reader() as conn:
            status_rows = conn.execute(
                select(runs_t.c.status, func.count()).group_by(runs_t.c.status)
            ).all()
            totals = conn.execute(
                select(
                    func.coalesce(func.sum(runs_t.c.input_tokens), 0),
                    func.coalesce(func.sum(runs_t.c.output_tokens), 0),
                    func.coalesce(func.sum(runs_t.c.cost_usd), 0.0),
                )
            ).one()
            pending_approvals = conn.execute(
                select(func.count()).select_from(approvals_t).where(approvals_t.c.status == "pending")
            ).scalar_one()
            n_agents = conn.execute(select(func.count()).select_from(agents_t)).scalar_one()
        # latency per step type (computed in Python: portable and fast enough for a dashboard)
        step_rows = self._all(
            select(steps_t.c.type, steps_t.c.name, steps_t.c.latency_ms, steps_t.c.ok)
            .order_by(steps_t.c.id.desc()).limit(5000)
        )

        def _latency(kind: str) -> dict[str, float]:
            values = sorted(r["latency_ms"] or 0.0 for r in step_rows if r["type"] == kind)
            if not values:
                return {"count": 0, "avg_ms": 0.0, "p95_ms": 0.0}
            p95 = values[min(len(values) - 1, int(0.95 * len(values)))]
            return {"count": len(values), "avg_ms": sum(values) / len(values), "p95_ms": p95}

        tool_stats: dict[str, dict[str, int]] = {}
        for r in step_rows:
            if r["type"] != "tool":
                continue
            s = tool_stats.setdefault(r["name"] or "?", {"calls": 0, "failures": 0})
            s["calls"] += 1
            s["failures"] += 0 if r["ok"] else 1

        by_status = {status: count for status, count in status_rows}
        return {
            "agents": n_agents,
            "runs_total": sum(by_status.values()),
            "runs_by_status": by_status,
            "pending_approvals": pending_approvals,
            "input_tokens": int(totals[0]),
            "output_tokens": int(totals[1]),
            "cost_usd": float(totals[2]),
            "llm_latency": _latency("decision"),
            "tool_latency": _latency("tool"),
            "tool_stats": tool_stats,
        }
