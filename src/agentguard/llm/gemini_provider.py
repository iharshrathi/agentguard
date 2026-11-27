"""Google Gemini provider (REST ``generateContent`` via httpx)."""

from __future__ import annotations

from typing import Any

import httpx

from agentguard.errors import LLMError
from agentguard.interfaces import LLMProvider, LLMResponse
from agentguard.llm.openai_provider import _post
from agentguard.models import Usage


class GeminiProvider(LLMProvider):
    name = "gemini"

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        timeout_s: float = 60.0,
        client: httpx.AsyncClient | None = None,
    ):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self._client = client

    @staticmethod
    def _convert(messages: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
        """Split out the system prompt and merge consecutive same-role messages."""
        system_parts: list[str] = []
        contents: list[dict[str, Any]] = []
        for m in messages:
            if m["role"] == "system":
                system_parts.append(str(m["content"]))
                continue
            role = "model" if m["role"] == "assistant" else "user"
            if contents and contents[-1]["role"] == role:
                contents[-1]["parts"][0]["text"] += "\n\n" + str(m["content"])
            else:
                contents.append({"role": role, "parts": [{"text": str(m["content"])}]})
        return "\n\n".join(system_parts), contents

    async def complete(
        self, messages, *, model, temperature=0.0, max_tokens=1024, metadata=None
    ) -> LLMResponse:
        system, contents = self._convert(messages)
        body: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens},
        }
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        url = f"{self.base_url}/models/{model}:generateContent"
        data = await _post(self._client, url, body, {"x-goog-api-key": self.api_key}, self.timeout_s)
        try:
            parts = data["candidates"][0]["content"]["parts"]
            text = "".join(p.get("text", "") for p in parts)
        except (KeyError, IndexError, TypeError) as exc:
            # usually a safety block or an empty candidate list
            raise LLMError(f"Gemini returned no usable candidate: {str(data)[:200]}") from exc
        usage = data.get("usageMetadata", {})
        return LLMResponse(
            text=text,
            model=model,
            usage=Usage(
                input_tokens=int(usage.get("promptTokenCount", 0)),
                output_tokens=int(usage.get("candidatesTokenCount", 0)),
            ),
        )
