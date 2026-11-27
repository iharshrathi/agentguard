# AgentGuard architecture

AgentGuard is built around one rule: **the agent proposes, the harness decides.**
An agent returns a `Decision` (`tool_call` or `final_answer`). Everything that can go wrong with
that decision is handled by the runtime, so safety does not depend on the model or framework.

## 1. Modules

```
                          ┌────────────── FastAPI (api/) ──────────────┐
                          │  routes · API-key auth · dashboard static  │
                          └───────────────────────┬────────────────────┘
                                                  │
                                       ┌──────────▼──────────┐
                                       │  ExecutionRuntime   │  runtime/
                                       │  the run loop       │
                                       └──┬───┬───┬───┬───┬──┘
        ┌─────────────┬─────────────┬─────┘   │   │   └─────┬──────────────┐
┌───────▼──────┐ ┌────▼─────┐ ┌─────▼────┐ ┌──▼───────────┐ ┌▼───────────┐ ┌▼────────────┐
│ AgentAdapter │ │ Context  │ │ Security │ │ Reliability  │ │ Tool       │ │ Tracing     │
│ adapters/    │ │ context/ │ │ security/│ │ reliability/ │ │ Registry   │ │ observab./  │
│ native,      │ │ + memory/│ │ RBAC,    │ │ retry,       │ │ tools/     │ │ OTel spans  │
│ callable,    │ │          │ │ approvals│ │ breaker,     │ │ + sandbox  │ │ + steps     │
│ LangGraph    │ │          │ │ audit    │ │ checkpoints, │ │            │ │             │
└───────┬──────┘ └──────────┘ └──────────┘ │ validation   │ └────────────┘ └─────────────┘
        │                                  └──────────────┘
┌───────▼──────┐                 All state goes through storage/ (SQLAlchemy Core:
│ LLMProvider  │                 SQLite or PostgreSQL). Short-term memory: KV store.
│ llm/         │                 Long-term memory: SQL rows + a vector store.
└──────────────┘
```

`container.py` (`build_container`) wires every module from `Settings`. Tests, the CLI and the API all
use it, so there is one place that decides which implementation is used.

### Interfaces (`interfaces.py`, `models.py`)

| Interface | Purpose | Implementations |
| --- | --- | --- |
| `AgentAdapter.decide(ctx) -> Decision` | Turn the current context into the next decision | native LLM (JSON protocol), `CallableAgent`, `LangGraphAdapter` |
| `LLMProvider` | Complete a chat and report token usage | OpenAI, Gemini, `SimulatedLLM`, `ScriptedLLM` |
| `VectorStore` | Add, search, delete embeddings | in-memory (hashed bag of words), ChromaDB |
| `KeyValueStore` | Short-term message and state storage | in-memory, Redis |

Adding a new framework means writing one adapter. Nothing else changes.

## 2. Run lifecycle

For every step the runtime does the following, in this order:

1. **Limits**: stop if `max_steps`, `max_duration_s`, `max_tokens`, `max_cost_usd` or the tool-call budget is exceeded.
2. **Context**: build the messages. The system prompt and the task are always kept; relevant long-term
   memory is added within the token budget; long observations are truncated; superseded duplicate
   observations are blanked; the newest messages are kept. `ContextOverflow` is raised only when the task itself does not fit.
3. **Ask the agent** for a `Decision` (with timeout and retry for transient LLM errors; unparsable replies are fed back as an error).
4. **Loop check**: identical repeated calls and alternating cycles terminate the run.
5. **Tool lookup**: an unknown tool is rejected, recorded as a hallucination and reported to the agent.
6. **RBAC**: the tool must be on the agent's allowlist and the agent's role must hold the tool's permission. Denials are audited.
7. **Input validation** against the tool's JSON schema.
8. **Human approval** when the tool requires it. The request is stored, polled and denied on timeout.
9. **Execute** through `FailureRecoveryManager`: per-call timeout, exponential backoff retries for
   *retryable* errors only, and a per-tool circuit breaker that counts only retryable failures.
10. **Output validation** against the tool's output schema.
11. **Trace and checkpoint**: a step row is written, OpenTelemetry spans are emitted, state is saved.

A `final_answer` is itself validated (`OutputValidator`) before the run is marked `succeeded`.

### Run states

```
pending → running ──► succeeded
              │  ├──► failed        (consecutive/total failure budget, bad LLM output, unhandled error)
              │  ├──► terminated    (guardrail: limit, loop, cancelled)
              │  ├──► awaiting_approval ⇄ running
              └──► interrupted      (process stopped mid-run; resumable)
```

`resume` is allowed from `failed`, `interrupted`, or `terminated` with reason `cancelled`. It reloads
the last checkpoint and continues. Because the checkpoint is written after a step completes, a tool
that finished but was not checkpointed will run again: execution is **at-least-once**.

## 3. Data model (`storage/store.py`)

| Table | Contents |
| --- | --- |
| `agents` | registered agent specs (provider, model, role, allowlist, limits) |
| `runs` | status, task, answer, token and cost totals, retries, failures, `source` (`api` or `eval:<id>`) |
| `steps` | the trace: one row per decision, tool call, observation or error |
| `audit_log` | every security-relevant action: allowed, denied, approved, resumed |
| `approvals` | pending and decided human approvals |
| `checkpoints` | latest serialised run state per run |
| `memories` | long-term facts and episodes (embeddings live in the vector store) |
| `evaluations` | benchmark reports |

All timestamps are float epoch seconds. SQLite access is serialised with a lock, for reads as well as
writes: with an in-memory database every thread shares one connection, and an unlocked read would roll
back another thread's uncommitted write (`tests/unit/test_store_concurrency.py` guards this).

## 4. Failure-handling matrix

| Failure | Detected by | Result |
| --- | --- | --- |
| Hallucinated tool | tool lookup | observation sent to agent; counted as hallucination |
| Forbidden tool | RBAC | audited denial; agent informed |
| Invalid arguments | JSON schema | rejected before execution |
| Tool raises | recovery manager | retried if retryable; otherwise returned as an observation |
| Tool hangs | timeout | counted as a retryable failure |
| Tool keeps failing | circuit breaker, failure budgets | breaker opens; run `failed` when the budget is used up |
| Garbage LLM output | protocol parser | error fed back; run fails after repeated garbage |
| Approval ignored | approval timeout | treated as denied |
| Infinite loop | `detect_loop` | `terminated` |
| Crash / restart | `mark_interrupted` at startup | `interrupted`, then `resume` |
| Context too large | context manager | truncation; `ContextOverflow` if the task alone does not fit |

## 5. Evaluation

`EvaluationEngine` runs every dataset case N times per agent, sequentially by default so seeded
simulated models are reproducible. For each run it records completion, correctness (expected answer
or required phrases), tool selection (Jaccard between expected and used tools), tool success,
hallucinations, duration, tokens, cost, and whether the run hit a failure and still succeeded
(recovery). `summarize` aggregates per agent. Evaluation runs are stored with source `eval:<id>` and
hidden from the default run list.

## 6. Observability

Every step is stored in `steps` (the source of truth for the dashboard). Spans are emitted through
the OpenTelemetry API; they are exported only when `AGENTGUARD_OTLP_ENDPOINT` or Langfuse keys are set
(Langfuse uses its OTLP endpoint with Basic auth).

## 7. Extension points

- **New tool**: `@harness.tools.tool(...)` with a name, JSON schema, permission, and optionally `requires_approval`.
- **New agent framework**: implement `AgentAdapter.decide`.
- **New LLM provider**: implement `LLMProvider` and register it in `llm/factory.py`.
- **New vector or KV backend**: implement the interface and select it in `memory/factory.py`.
- **New metrics**: extend `evaluation/analysis.py` and `summarize`.

## 8. Design decisions

- **The framework is not the harness.** LangGraph is supported through duck typing, never imported by the core.
- **Fail closed.** Unknown tool, missing permission, unanswered approval: all deny.
- **Retry only what can succeed.** Validation and permission errors are never retried and never trip a breaker.
- **Small, explicit state.** One SQL schema, one checkpoint per run, no hidden global state.

## 9. Known limitations

Synchronous SQLAlchemy inside async code; single-process run state and approval polling; at-least-once
tool execution on resume; estimated token counts and approximate prices; lexical default embeddings;
heuristic hallucination detection; OpenAI, Gemini, OTLP/Langfuse and PostgreSQL not exercised against
live services in development. See the README for details.
