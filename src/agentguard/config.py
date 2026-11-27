"""Application settings, read from environment variables (and an optional .env file)."""

from __future__ import annotations

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="AGENTGUARD_", env_file=".env", extra="ignore", populate_by_name=True
    )

    # storage
    database_url: str = "sqlite:///./agentguard.db"
    redis_url: str = ""
    vector_backend: str = "memory"  # "memory" | "chroma"
    chroma_path: str = "./.chroma"

    # providers (the conventional un-prefixed variable names are accepted too)
    openai_api_key: str = Field(
        default="", validation_alias=AliasChoices("OPENAI_API_KEY", "AGENTGUARD_OPENAI_API_KEY")
    )
    openai_base_url: str = "https://api.openai.com/v1"
    gemini_api_key: str = Field(
        default="", validation_alias=AliasChoices("GEMINI_API_KEY", "AGENTGUARD_GEMINI_API_KEY")
    )
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta"

    # security
    api_keys: str = ""  # "key1:admin,key2:viewer"; empty = auth disabled
    workspace_dir: str = "./workspace"
    approval_timeout_s: float = 300.0
    approval_poll_s: float = 0.25
    sandbox_image: str = "python:3.12-slim"
    benchmarks_dir: str = "./benchmarks"
    cors_origins: str = "http://localhost:5173"

    # memory
    memory_ttl_s: float = 60 * 60 * 24 * 30  # long-term memories older than this are ignored
    memory_min_score: float = 0.25

    # observability
    otlp_endpoint: str = ""
    langfuse_public_key: str = Field(
        default="", validation_alias=AliasChoices("LANGFUSE_PUBLIC_KEY", "AGENTGUARD_LANGFUSE_PUBLIC_KEY")
    )
    langfuse_secret_key: str = Field(
        default="", validation_alias=AliasChoices("LANGFUSE_SECRET_KEY", "AGENTGUARD_LANGFUSE_SECRET_KEY")
    )
    langfuse_host: str = Field(
        default="https://cloud.langfuse.com",
        validation_alias=AliasChoices("LANGFUSE_HOST", "AGENTGUARD_LANGFUSE_HOST"),
    )
    log_level: str = "INFO"

    def parsed_api_keys(self) -> dict[str, str]:
        """Return ``{api_key: role}`` from the ``api_keys`` setting."""
        result: dict[str, str] = {}
        for item in self.api_keys.split(","):
            item = item.strip()
            if not item:
                continue
            key, _, role = item.partition(":")
            result[key.strip()] = (role or "viewer").strip()
        return result
