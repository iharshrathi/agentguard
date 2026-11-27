"""Wires every module together. This is the only place that knows about all of them."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from agentguard.agents.registry import AgentRegistry
from agentguard.config import Settings
from agentguard.context.manager import ContextManager
from agentguard.evaluation.engine import EvaluationEngine
from agentguard.memory.factory import build_vector_store
from agentguard.memory.kv import build_kv
from agentguard.memory.manager import MemoryManager
from agentguard.observability.tracing import Observability
from agentguard.reliability.manager import FailureRecoveryManager, RecoveryConfig
from agentguard.reliability.validation import OutputValidator
from agentguard.runtime.runtime import ExecutionRuntime
from agentguard.security.manager import SecurityManager
from agentguard.storage.store import Store
from agentguard.tools.builtin import Outbox, register_builtin_tools
from agentguard.tools.registry import ToolRegistry
from agentguard.tools.sandbox import DockerSandbox


@dataclass
class Container:
    settings: Settings
    store: Store
    tools: ToolRegistry
    agents: AgentRegistry
    security: SecurityManager
    memory: MemoryManager
    context: ContextManager
    recovery: FailureRecoveryManager
    observability: Observability
    validator: OutputValidator
    runtime: ExecutionRuntime
    evaluation: EvaluationEngine
    outbox: Outbox

    def close(self) -> None:
        self.store.close()


def build_container(
    settings: Settings | None = None, recovery_config: RecoveryConfig | None = None,
    sandbox: DockerSandbox | None = None,
) -> Container:
    settings = settings or Settings()
    store = Store(settings.database_url)
    store.create_all()

    tools = ToolRegistry()
    outbox = register_builtin_tools(
        tools, Path(settings.workspace_dir),
        sandbox or DockerSandbox(image=settings.sandbox_image),
    )
    agents = AgentRegistry(store, tools, settings)
    security = SecurityManager(store, approval_timeout_s=settings.approval_timeout_s,
                               poll_s=settings.approval_poll_s)
    memory = MemoryManager(store, build_vector_store(settings), build_kv(settings.redis_url),
                           ttl_s=settings.memory_ttl_s, min_score=settings.memory_min_score)
    memory.load()
    context = ContextManager()
    recovery = FailureRecoveryManager(recovery_config)
    observability = Observability(store, settings)
    validator = OutputValidator()
    runtime = ExecutionRuntime(
        store=store, agents=agents, tools=tools, security=security, memory=memory,
        context=context, recovery=recovery, observability=observability, validator=validator,
    )
    return Container(
        settings=settings, store=store, tools=tools, agents=agents, security=security,
        memory=memory, context=context, recovery=recovery, observability=observability,
        validator=validator, runtime=runtime, evaluation=EvaluationEngine(runtime, store),
        outbox=outbox,
    )
