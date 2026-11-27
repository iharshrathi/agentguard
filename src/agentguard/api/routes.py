"""REST endpoints. Handlers stay thin: they validate input and call the modules."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from agentguard.api.auth import Principal, require
from agentguard.container import Container
from agentguard.errors import AgentNotFound, RunNotFound
from agentguard.evaluation.analysis import analyze_run
from agentguard.evaluation.dataset import list_datasets, load_dataset
from agentguard.models import AgentSpec, RunLimits, RunResult

router = APIRouter(prefix="/api")

VIEWER = require("viewer")
DEVELOPER = require("developer")
ADMIN = require("admin")


def container_of(request: Request) -> Container:
    return request.app.state.container


# ---- request bodies -------------------------------------------------------------
class RunRequest(BaseModel):
    agent: str
    task: str = Field(min_length=1, max_length=20_000)
    limits: RunLimits | None = None
    wait: bool = False  # True: block until the run finishes and return the result


class ApprovalDecision(BaseModel):
    approved: bool
    reason: str = ""


class MemoryRequest(BaseModel):
    agent: str
    content: str = Field(min_length=1, max_length=5000)
    kind: str = "fact"


class EvaluationRequest(BaseModel):
    dataset: str
    agents: list[str] = Field(min_length=1)
    repeats: int = Field(default=1, ge=1, le=50)
    concurrency: int = Field(default=1, ge=1, le=8)


# ---- agents & tools -------------------------------------------------------------
@router.post("/agents", status_code=201)
def register_agent(spec: AgentSpec, request: Request, _: Principal = DEVELOPER) -> dict[str, Any]:
    """Register (or update) a native LLM agent. Code-based agents are registered from Python."""
    c = container_of(request)
    c.agents.register(spec)
    return spec.model_dump(mode="json")


@router.get("/agents")
def list_agents(request: Request, _: Principal = VIEWER) -> list[dict[str, Any]]:
    c = container_of(request)
    return [{**s.model_dump(mode="json"), "loaded": c.agents.is_loaded(s.name)} for s in c.agents.list()]


@router.get("/agents/{name}")
def get_agent(name: str, request: Request, _: Principal = VIEWER) -> dict[str, Any]:
    c = container_of(request)
    spec = c.agents.get_spec(name)
    return {**spec.model_dump(mode="json"), "loaded": c.agents.is_loaded(name)}


@router.delete("/agents/{name}", status_code=204)
def delete_agent(name: str, request: Request, _: Principal = ADMIN) -> None:
    if not container_of(request).agents.unregister(name):
        raise AgentNotFound(f"Agent '{name}' is not registered")


@router.get("/tools")
def list_tools(request: Request, _: Principal = VIEWER) -> list[dict[str, Any]]:
    return container_of(request).tools.specs()


# ---- runs -------------------------------------------------------------------------
@router.post("/runs", response_model=None)
async def create_run(
    body: RunRequest, request: Request, _: Principal = DEVELOPER
) -> RunResult | JSONResponse:
    c = container_of(request)
    if body.wait:
        return await c.runtime.run(body.agent, body.task, limits=body.limits)
    run_id = c.runtime.start(body.agent, body.task, limits=body.limits)
    return JSONResponse({"run_id": run_id, "status": "pending"}, status_code=202)


@router.get("/runs")
def list_runs(
    request: Request, status: str | None = None, agent: str | None = None,
    include_eval: bool = False, limit: int = Query(100, ge=1, le=500), offset: int = Query(0, ge=0),
    _: Principal = VIEWER,
) -> list[dict[str, Any]]:
    return container_of(request).store.list_runs(status, agent, limit, offset, include_eval)


def _get_run(c: Container, run_id: str) -> dict[str, Any]:
    run = c.store.get_run(run_id)
    if run is None:
        raise RunNotFound(f"Run '{run_id}' does not exist")
    return run


@router.get("/runs/{run_id}")
def get_run(run_id: str, request: Request, _: Principal = VIEWER) -> dict[str, Any]:
    c = container_of(request)
    run = _get_run(c, run_id)
    return {**run, "step_count": run["steps"], "active": c.runtime.is_active(run_id),
            "steps": c.store.list_steps(run_id),  # the execution trace (replaces the numeric column)
            "approvals": c.store.list_approvals(run_id=run_id)}


@router.get("/runs/{run_id}/analysis")
def run_analysis(run_id: str, request: Request, _: Principal = VIEWER) -> dict[str, Any]:
    c = container_of(request)
    return analyze_run(_get_run(c, run_id), c.store.list_steps(run_id))


@router.post("/runs/{run_id}/cancel")
def cancel_run(run_id: str, request: Request, _: Principal = DEVELOPER) -> dict[str, Any]:
    c = container_of(request)
    _get_run(c, run_id)
    return {"cancelled": c.runtime.cancel(run_id)}


@router.post("/runs/{run_id}/resume", status_code=202)
def resume_run(run_id: str, request: Request, _: Principal = DEVELOPER) -> dict[str, Any]:
    c = container_of(request)
    c.runtime.start_resume(run_id)
    return {"run_id": run_id, "status": "running"}


# ---- approvals, audit -------------------------------------------------------------
@router.get("/approvals")
def list_approvals(
    request: Request, status: str | None = None, _: Principal = VIEWER
) -> list[dict[str, Any]]:
    return container_of(request).store.list_approvals(status)


@router.post("/approvals/{approval_id}/decision")
def decide_approval(
    approval_id: str, body: ApprovalDecision, request: Request, who: Principal = ADMIN
) -> dict[str, Any]:
    c = container_of(request)
    if c.store.get_approval(approval_id) is None:
        raise HTTPException(status_code=404, detail="Approval not found")
    if not c.security.decide(approval_id, body.approved, who.name, body.reason):
        raise HTTPException(status_code=409, detail="Approval was already decided")
    return c.store.get_approval(approval_id) or {}


@router.get("/audit")
def audit_log(
    request: Request, run_id: str | None = None, limit: int = Query(200, ge=1, le=1000),
    _: Principal = VIEWER,
) -> list[dict[str, Any]]:
    return container_of(request).store.list_audit(run_id, limit)


# ---- memory --------------------------------------------------------------------------
@router.post("/memory", status_code=201)
def add_memory(body: MemoryRequest, request: Request, _: Principal = DEVELOPER) -> dict[str, str]:
    c = container_of(request)
    c.agents.get_spec(body.agent)
    return {"id": c.memory.remember(body.agent, body.content, body.kind)}


@router.get("/memory")
def list_memory(request: Request, agent: str | None = None, _: Principal = VIEWER) -> list[dict[str, Any]]:
    return container_of(request).store.list_memories(agent)


@router.get("/memory/search")
def search_memory(
    request: Request, agent: str, q: str, k: int = Query(3, ge=1, le=20), _: Principal = VIEWER
) -> list[dict[str, Any]]:
    found = container_of(request).memory.recall(agent, q, k=k)
    return [{"id": m.id, "content": m.content, "score": m.score, "age_s": m.age_s} for m in found]


@router.delete("/memory/{memory_id}", status_code=204)
def delete_memory(memory_id: str, request: Request, _: Principal = DEVELOPER) -> None:
    if not container_of(request).memory.forget(memory_id):
        raise HTTPException(status_code=404, detail="Memory not found")


# ---- evaluations --------------------------------------------------------------------
@router.get("/datasets")
def datasets(request: Request, _: Principal = VIEWER) -> list[dict[str, object]]:
    return list_datasets(_benchmarks_dir(container_of(request)))


def _benchmarks_dir(c: Container) -> Path:
    return Path(c.settings.benchmarks_dir)


@router.post("/evaluations", status_code=202)
async def start_evaluation(
    body: EvaluationRequest, request: Request, _: Principal = DEVELOPER
) -> dict[str, str]:
    c = container_of(request)
    try:
        dataset = load_dataset(_benchmarks_dir(c), body.dataset)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    for name in body.agents:
        c.agents.get_adapter(name)  # 404/409 if unknown or not loaded
    eval_id = c.store.create_eval(dataset.name, body.agents, body.repeats)
    task = asyncio.create_task(
        c.evaluation.run_stored(eval_id, dataset, body.agents, body.repeats,
                                concurrency=body.concurrency))
    background: set[asyncio.Task[None]] = request.app.state.background
    background.add(task)
    task.add_done_callback(background.discard)
    return {"id": eval_id, "status": "running"}


@router.get("/evaluations")
def list_evaluations(request: Request, _: Principal = VIEWER) -> list[dict[str, Any]]:
    return container_of(request).store.list_evals()


@router.get("/evaluations/{eval_id}")
def get_evaluation(eval_id: str, request: Request, _: Principal = VIEWER) -> dict[str, Any]:
    row = container_of(request).store.get_eval(eval_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Evaluation not found")
    return row


# ---- metrics ---------------------------------------------------------------------------
@router.get("/metrics")
def metrics(request: Request, _: Principal = VIEWER) -> dict[str, Any]:
    c = container_of(request)
    return {**c.store.metrics_summary(), "circuit_breakers": c.recovery.breakers.states()}
