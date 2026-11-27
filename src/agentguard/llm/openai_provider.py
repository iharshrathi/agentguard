"""OpenAI-compatible chat completions provider (plain HTTP via httpx, no SDK needed)."""

from __future__ import annotations

from typing import Any

import httpx

from agentguard.errors import LLMError
from agentguard.interfaces import LLMProvider, LLMResponse
from agentguard.models import Usage


class OpenAIProvider(LLMProvider):
    name = "openai"

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        timeout_s: float = 60.0,
        client: httpx.AsyncClient | None = None,
    ):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self._client = client  # tests inject a client with a mock transport

    async def complete(
        self, messages, *, model, temperature=0.0, max_tokens=1024, metadata=None
    ) -> LLMResponse:
        body: dict[str, Any] = {
            "model": model,
            "messages": [{"role": m["role"], "content": m["content"]} for m in messages],
            "max_completion_tokens": max_tokens,
        }
        # reasoning models reject a temperature parameter
        if not model.startswith(("o1", "o3", "o4", "gpt-5")):
            body["temperature"] = temperature
        headers = {"Authorization": f"Bearer {self.api_key}"}
        data = await _post(self._client, f"{self.base_url}/chat/completions", body, headers, self.timeout_s)
        try:
            text = data["choices"][0]["message"]["content"] or ""
            usage = data.get("usage", {})
            return LLMResponse(
                text=text,
                model=data.get("model", model),
                usage=Usage(
                    input_tokens=int(usage.get("prompt_tokens", 0)),
                    output_tokens=int(usage.get("completion_tokens", 0)),
                ),
            )
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"Unexpected OpenAI response shape: {exc}") from exc


async def _post(
    client: httpx.AsyncClient | None, url: str, body: dict, headers: dict, timeout_s: float
) -> dict:
    """POST JSON and translate HTTP problems into ``LLMError`` (retryable when transient)."""
    try:
        if client is not None:
            response = await client.post(url, json=body, headers=headers)
        else:
            async with httpx.AsyncClient(timeout=timeout_s) as tmp:
                response = await tmp.post(url, json=body, headers=headers)
    except (httpx.TimeoutException, httpx.TransportError) as exc:
        raise LLMError(f"Network error calling LLM: {exc}", retryable=True) from exc
    if response.status_code == 429 or response.status_code >= 500:
        raise LLMError(f"LLM HTTP {response.status_code}: {response.text[:200]}", retryable=True)
    if response.status_code >= 400:
        raise LLMError(f"LLM HTTP {response.status_code}: {response.text[:200]}", retryable=False)
    try:
        return response.json()
    except ValueError as exc:
        raise LLMError("LLM returned invalid JSON", retryable=True) from exc
