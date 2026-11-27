"""FastAPI application factory (the API Gateway)."""

from __future__ import annotations

import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from agentguard import __version__
from agentguard.api.routes import router
from agentguard.container import Container, build_container
from agentguard.errors import (
    AgentGuardError,
    AgentNotAvailable,
    AgentNotFound,
    ConfigurationError,
    PermissionDenied,
    RunNotFound,
    RunStateError,
    ToolNotFound,
)

log = logging.getLogger("agentguard")

STATUS_FOR_ERROR: dict[type[AgentGuardError], int] = {
    AgentNotFound: 404, RunNotFound: 404, ToolNotFound: 404,
    AgentNotAvailable: 409, RunStateError: 409,
    ConfigurationError: 400, PermissionDenied: 403,
}


def create_app(container: Container | None = None) -> FastAPI:
    container = container or build_container()
    logging.basicConfig(level=container.settings.log_level,
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        interrupted = container.runtime.mark_interrupted()
        loaded = container.agents.load_from_store()
        log.info("AgentGuard started: %d agent(s) loaded, %d run(s) marked interrupted",
                 loaded, interrupted)
        yield
        for task in list(app.state.background):
            task.cancel()
        await container.runtime.shutdown()
        container.close()

    app = FastAPI(title="AgentGuard", version=__version__, lifespan=lifespan,
                  description="Execution and control layer for AI agents.")
    app.state.container = container
    app.state.background = set()  # keeps references so background tasks are not garbage-collected

    origins = [o.strip() for o in container.settings.cors_origins.split(",") if o.strip()]
    if origins:
        app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["*"],
                           allow_headers=["*"])

    @app.exception_handler(AgentGuardError)
    async def handle_agentguard_error(_: Request, exc: AgentGuardError) -> JSONResponse:
        status = next((s for cls, s in STATUS_FOR_ERROR.items() if isinstance(exc, cls)), 400)
        return JSONResponse({"error": exc.code, "message": str(exc)}, status_code=status)

    @app.get("/health", tags=["meta"])
    async def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    app.include_router(router)

    dashboard_dir = Path(os.environ.get("AGENTGUARD_DASHBOARD_DIR", "dashboard/dist"))
    if dashboard_dir.is_dir():  # mounted last so it never shadows the API
        app.mount("/", StaticFiles(directory=dashboard_dir, html=True), name="dashboard")
    return app


def app_factory() -> FastAPI:
    """Entry point for ``uvicorn agentguard.api.app:app_factory --factory``."""
    return create_app()

