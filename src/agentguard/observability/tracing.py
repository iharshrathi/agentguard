"""Observability: structured step records (database), OpenTelemetry spans, Langfuse export."""

from __future__ import annotations

import base64
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from agentguard.config import Settings
from agentguard.models import Usage
from agentguard.storage.store import Store
from agentguard.utils import truncate

log = logging.getLogger("agentguard")


class _NoopSpan:
    def set_attribute(self, key: str, value: Any) -> None:
        pass


def _build_tracer(settings: Settings) -> Any:
    """Return an OpenTelemetry tracer, or None if OpenTelemetry is not usable.

    * AGENTGUARD_OTLP_ENDPOINT    -> export spans to any OTLP/HTTP collector
    * LANGFUSE_PUBLIC/SECRET_KEY  -> export spans to Langfuse's OpenTelemetry endpoint
    With neither set, spans go to the global provider (a no-op unless your app configures one).
    """
    try:
        from opentelemetry import trace
    except ImportError:
        return None
    endpoints: list[tuple[str, dict[str, str]]] = []
    if settings.otlp_endpoint:
        endpoints.append((settings.otlp_endpoint, {}))
    if settings.langfuse_public_key and settings.langfuse_secret_key:
        token = base64.b64encode(
            f"{settings.langfuse_public_key}:{settings.langfuse_secret_key}".encode()
        ).decode()
        url = settings.langfuse_host.rstrip("/") + "/api/public/otel/v1/traces"
        endpoints.append((url, {"Authorization": f"Basic {token}"}))
    if not endpoints:
        return trace.get_tracer("agentguard")
    try:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
    except ImportError:
        log.warning("OTLP export requested but 'opentelemetry-exporter-otlp-proto-http' is missing "
                    "(pip install agentguard[otlp])")
        return trace.get_tracer("agentguard")
    provider = TracerProvider(resource=Resource.create({"service.name": "agentguard"}))
    for url, headers in endpoints:
        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=url, headers=headers)))
    return provider.get_tracer("agentguard")


class Observability:
    def __init__(self, store: Store, settings: Settings | None = None):
        self.store = store
        self._tracer = _build_tracer(settings or Settings())

    @contextmanager
    def span(self, name: str, **attributes: Any) -> Iterator[Any]:
        """Open an OpenTelemetry span (does nothing if tracing is not configured)."""
        if self._tracer is None:
            yield _NoopSpan()
            return
        with self._tracer.start_as_current_span(name) as span:
            for key, value in attributes.items():
                if isinstance(value, (str, bool, int, float)):
                    span.set_attribute(key, value)
            yield span

    def record(
        self, run_id: str, idx: int, type_: str, *, name: str = "", ok: bool | None = None,
        data: dict[str, Any] | None = None, latency_ms: float = 0.0,
        usage: Usage | None = None, cost_usd: float = 0.0,
    ) -> None:
        """Persist one step of the execution trace and mirror it to the log."""
        usage = usage or Usage()
        self.store.add_step(
            run_id, idx, type_, name=name, ok=ok, data=data or {}, latency_ms=latency_ms,
            input_tokens=usage.input_tokens, output_tokens=usage.output_tokens, cost_usd=cost_usd,
        )
        log.info("run=%s step=%s type=%s name=%s ok=%s %s", run_id, idx, type_, name, ok,
                 truncate(str(data or {}), 200))
