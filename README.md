# AgentGuard

**An autonomous-agent harness and reliability platform.** AgentGuard wraps *any* agent (an LLM, a
LangGraph graph, a plain Python function) in a runtime that enforces limits, permissions, approvals,
retries, timeouts, circuit breakers, checkpoints and full tracing, and then lets you *measure* how
reliable the agent really is.

[![CI](https://github.com/iharshrathi/agentguard/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)

> **New to agent harnesses?** Read [What is a harness?](#what-is-a-harness) first, then run
> [the 60-second quickstart](#quickstart). Everything runs offline with simulated models, no API key needed.

---

## What is a harness?

An LLM agent is a loop: *think → pick a tool → look at the result → repeat*. Left alone, that loop can
call tools it should not, run forever, repeat itself, hallucinate tools, or crash on one flaky API.

A **harness** is the code *around* the agent that makes the loop safe and observable. In AgentGuard
the agent has exactly one job: **propose the next `Decision`** (`tool_call` or `final_answer`).
The runtime does everything else:

```
 limits → build context → ask agent → loop check → find tool → RBAC → validate input
        → human approval → execute (timeout, retry, circuit breaker) → validate output
        → trace → checkpoint → (repeat)
```

Because the agent never touches a tool directly, the same guarantees hold whichever framework or model
produced the decision.

## Features

| Area | What you get |
| --- | --- |
| Agent runtime | Register agents; OpenAI, Gemini, simulated and scripted LLMs; callable and LangGraph adapters; step / time / token / cost limits; loop detection |
| Tools | Registry with JSON-schema validation, RBAC (agent allowlist + role permissions), human approval, audit trail, Docker sandbox for code |
| Memory | Short-term (in-process or Redis) and long-term (SQL + vector retrieval: built-in or ChromaDB) with TTL, dedupe, per-agent isolation; token-budgeted context manager |
| Reliability | Retries with exponential backoff, per-call timeouts, circuit breakers, checkpoint after every step, resume, output validation |
| Evaluation | Completion, tool accuracy, success rate, correctness, hallucination, time, tokens, cost, recovery; benchmark datasets; repeatable seeded runs; compare agents |
| Observability | Step-level trace in the DB, OpenTelemetry spans (OTLP export, Langfuse-compatible), React dashboard |
| API | FastAPI with interactive docs at `/docs`, API-key auth with `viewer < developer < admin` roles |

## Quickstart

Requires Python 3.10+.

```bash
git clone https://github.com/iharshrathi/agentguard.git && cd agentguard
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

python examples/quickstart.py     # watch the harness reject a hallucinated tool, then recover
pytest                            # run the whole test suite
agentguard serve                  # API + docs on http://127.0.0.1:8000/docs
```

### Dashboard

```bash
make dashboard        # builds dashboard/dist (needs Node 18+); `agentguard serve` then serves it at /
make dashboard-dev    # or: hot reload on http://localhost:5173 (API on :8000)
```

### Docker (API + dashboard + PostgreSQL + Redis)

```bash
cp .env.example .env     # optionally add OPENAI_API_KEY / GEMINI_API_KEY
docker compose up --build   # open http://localhost:8000
```

### Try the API

```bash
curl -X POST localhost:8000/api/agents -H 'content-type: application/json' -d '{
  "name": "demo", "provider": "simulated", "model": "mock-strong", "role": "operator",
  "allowed_tools": ["calculator", "read_file", "send_email"]}'

curl -X POST localhost:8000/api/runs -H 'content-type: application/json' \
  -d '{"agent": "demo", "task": "Calculate 12 * 7 + 3", "wait": true}'
```

Use `"provider": "openai"` (`gpt-4o-mini`, …) or `"gemini"` (`gemini-1.5-flash`, …) with the matching
API key to use a real model.

## Guardrails at a glance

| Problem | What the harness does | Run ends as |
| --- | --- | --- |
| Agent runs too long / too costly | Enforces `max_steps`, `max_duration_s`, `max_tokens`, `max_cost_usd` | `terminated` (guardrail) |
| Agent repeats itself | Detects repeated identical calls and ping-pong patterns | `terminated` (loop) |
| Agent invents a tool | Rejects it, tells the agent, counts it as a hallucination | continues |
| Agent uses a forbidden tool | RBAC denies and writes an audit entry | continues |
| Bad tool arguments | JSON-schema validation fails before execution | continues |
| Dangerous action | Waits for human approval; timeout counts as denied | continues |
| Flaky tool | Retries retryable errors with exponential backoff; the breaker opens after repeated failures | continues / `failed` |
| Slow tool | Per-call timeout | continues |
| Process crash / restart | Checkpoint after every step; interrupted runs can be resumed | `interrupted` → resumable |
| Context too large | Truncates old observations, keeps the system prompt and task, adds memory within the token budget | continues |

## Writing your own tool and agent

```python
from agentguard.config import Settings
from agentguard.container import build_container

harness = build_container(Settings(database_url="sqlite://"))

@harness.tools.tool(
    name="get_weather", description="Return the weather for a city.",
    input_schema={"type": "object", "properties": {"city": {"type": "string"}},
                  "required": ["city"], "additionalProperties": False},
    permission="read",
)
def get_weather(city: str) -> str:
    return f"Sunny in {city}"
```

An agent is anything that returns a decision. See
[`examples/custom_tool_and_agent.py`](examples/custom_tool_and_agent.py) (plain Python) and
[`examples/langgraph_agent.py`](examples/langgraph_agent.py) (LangGraph; the adapter is duck-typed,
so AgentGuard itself does not import LangGraph).

## Evaluation and benchmarks

```bash
agentguard bench --repeats 5      # compares a strong and a weak simulated agent on benchmarks/core.json
```

Results land in `benchmarks/results/` (`.json` and `.md`). The dashboard's *Evaluations* page and
`POST /api/evaluations` do the same through the API.

> The built-in simulated models make runs **repeatable** and measure the *harness* (how much of a weak
> agent's behaviour it recovers). They say nothing about the quality of a real LLM. Point `--model
> openai:gpt-4o-mini` at a real model to benchmark that.

## Configuration

All settings are environment variables (or `.env`); see [`.env.example`](.env.example).

| Variable | Default | Meaning |
| --- | --- | --- |
| `AGENTGUARD_DATABASE_URL` | `sqlite:///./agentguard.db` | SQLite or `postgresql+psycopg://…` |
| `AGENTGUARD_REDIS_URL` | empty | Short-term memory in Redis (in-process if empty or unreachable) |
| `AGENTGUARD_VECTOR_BACKEND` | `memory` | `memory` or `chroma` (`pip install .[chroma]`) |
| `OPENAI_API_KEY` / `GEMINI_API_KEY` | empty | Provider keys |
| `AGENTGUARD_API_KEYS` | empty | `key:role,key:role`; empty disables auth (development only) |
| `AGENTGUARD_WORKSPACE_DIR` | `./workspace` | The only directory file tools may touch |
| `AGENTGUARD_APPROVAL_TIMEOUT_S` | `300` | Unanswered approvals are denied after this |
| `AGENTGUARD_OTLP_ENDPOINT` | empty | OpenTelemetry collector |
| `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` / `LANGFUSE_HOST` | empty | Langfuse tracing |

## Project layout

```
src/agentguard/
  runtime/       the execution loop, run state, loop detection
  adapters/      native LLM, callable, LangGraph; the Decision protocol
  llm/           OpenAI, Gemini, simulated and scripted providers, pricing
  tools/         registry, built-in tools, Docker sandbox
  security/      RBAC, approvals, audit
  reliability/   retry, circuit breaker, checkpoints, output validation
  memory/        short-term KV, long-term vector memory
  context/       token-budgeted context builder
  evaluation/    metrics, hallucination checks, datasets, engine
  observability/ tracing (OpenTelemetry)
  storage/       SQLAlchemy tables
  api/           FastAPI app, routes, auth
dashboard/       React + Vite + Tailwind
benchmarks/      datasets and generated reports
tests/           unit, integration (10 scenarios), system
examples/        runnable demos
docs/ARCHITECTURE.md
```

More detail: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Testing

```bash
make test    # unit + integration + system tests
make lint    # ruff
```

The integration suite (`tests/integration/test_runtime_scenarios.py`) is organised around the failure
scenarios a harness must survive: successful execution, invalid tool calls, timeouts, repeated
failures, incorrect LLM responses, unauthorized access, infinite loops, human approval, crash and
resume, and context/memory pressure. Unit tests cover each module on its own, and system tests drive
the real FastAPI app and the benchmark.

## Security notes

- Without `AGENTGUARD_API_KEYS` the API is open. Set keys before exposing it.
- File tools are confined to the workspace directory.
- `run_python` runs code in a throwaway Docker container (no network, memory and CPU limits). It needs
  access to a Docker daemon. `docker-compose.yml` deliberately does **not** mount `/var/run/docker.sock`
  into the app container, because that socket is root on the host. Without it, `run_python` reports the
  sandbox as unavailable. Enable it only on a host you trust, or run the app outside Docker.
- Change the default PostgreSQL password in `docker-compose.yml` for anything beyond local use.

## Verification status and limitations

Verified in development: the full pytest suite on Python 3.10 to 3.13, lint, the dashboard build, a live
server exercised with curl and a browser, the examples, and a benchmark run.

Not verified, or deliberately simple. Please read before relying on it:

- OpenAI and Gemini adapters were tested with mocked HTTP transports, not live accounts.
- OTLP and Langfuse export were not tested against a live collector.
- PostgreSQL support was checked by compiling the schema, not against a running server, and the Docker
  image has not been built in CI yet (the workflow does this on first push).
- Storage uses synchronous SQLAlchemy inside async code, which is fine for a single process but will
  block the event loop under heavy load.
- Approvals are DB-polled and run state lives in one process: run **one** server process. Tool calls
  are *at-least-once* when a run is resumed after a crash, so make side-effecting tools idempotent.
- Token counts are estimated (about 4 characters per token) and prices in `llm/pricing.py` are approximate.
- The default embedder is lexical (hashed bag of words), not semantic. Use ChromaDB for semantic search.
- The hallucination detector is heuristic (unknown or invalid tool calls, ungrounded numbers).

## License

MIT, see [LICENSE](LICENSE).
